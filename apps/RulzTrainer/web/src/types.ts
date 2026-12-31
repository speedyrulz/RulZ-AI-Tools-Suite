// The shapes of /api/v1/state and the live topics (docs/new-ui-contract.md).

export type RunState = 'running' | 'finished' | 'failed' | 'stopped' | 'idle'

export interface Activity {
  text: string | null
  line: string | null
  stale: boolean
}

export interface Run {
  id: string | null
  job: string
  state: RunState
  stage: string | null
  step: number | null
  total: number | null
  frac: number | null
  eta_seconds: number | null
  /** Seconds since this launch's training steps began (null before them, and from a server that does not send it). */
  elapsed_seconds?: number | null
  setup: boolean
  setup_frac: number | null
  activity: Activity | null
}

export interface Queue {
  waiting: number
  paused: boolean
}

export interface Autostop {
  armed: boolean
  seconds_left: number | null
}

export type DiskLevel = 'ok' | 'warning' | 'critical'

export interface Machine {
  free_gb: number | null
  level: DiskLevel
  rows: { label: string; free: number; total: number; path?: string }[]
}

export interface Credit {
  dollars: number
  hours_left: number | null
}

export interface AppState {
  version: string | null
  local: boolean
  instance: { id: number | string } | null
  run: Run | null
  queue: Queue | null
  autostop: Autostop | null
  machine: Machine | null
  credit: Credit | null
  /** Only there (and true) where SaladCloud is switched on. */
  salad?: boolean
}

export const EMPTY_STATE: AppState = {
  version: null,
  local: true,
  instance: null,
  run: null,
  queue: null,
  autostop: null,
  machine: null,
  credit: null
}
