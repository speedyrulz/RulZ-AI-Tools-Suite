// Coding practice on the phone: read only. The phone shows the scoreboard and the runs (coding:state, coding:kit and
// the coding:changed event); starting, stopping and deleting runs is the computer's alone.
import { codingScoreboard, scoreText, summarizeCodingRun, type CodingScoreRow } from '@shared/coding'
import type { CodingItemStatus, CodingKit, CodingRun, CodingState } from '@shared/types'
import type { InvokeChannel } from '@shared/ipc'

/** The only requests the coding practice sheet makes. */
export const CODING_PHONE_CHANNELS: readonly InvokeChannel[] = ['coding:state', 'coding:kit']

export const OLD_CODING_MSG = 'Update RulZ Coding Agent on the computer to see coding practice from the phone.'

/** A computer running an older RulZ Coding Agent doesn't know the coding requests. */
export function isOldCodingError(e: unknown): boolean {
  return /coding:(state|kit)/.test(e instanceof Error ? e.message : String(e))
}

export const CODING_STATUS: Record<CodingItemStatus, { label: string; tone: 'neutral' | 'accent' | 'warn' | 'danger' | 'ok' }> = {
  pending: { label: 'Not run', tone: 'neutral' },
  running: { label: 'Running', tone: 'accent' },
  works: { label: 'Works', tone: 'ok' },
  broken: { label: 'Broken', tone: 'danger' },
  'could-not-run': { label: 'Not graded', tone: 'warn' },
  error: { label: 'Error', tone: 'neutral' },
  stopped: { label: 'Stopped', tone: 'neutral' }
}

const baseName = (p: string): string => p.split(/[\\/]/).filter(Boolean).at(-1) ?? p

/** One scoreboard line as the phone shows it. */
export interface PhoneScoreLine {
  key: string
  model: string
  settings: string
  kit: string
  build: string
  fix: string
  all: string
  /** "4 runs", with "OpenRouter" or "rental" when it ran off the computer. */
  note: string
  /** A line of another kit version than the computer's now: shown faded. */
  oldKit: boolean
}

export function phoneScoreLines(runs: CodingRun[], kitVersion: string | null): PhoneScoreLine[] {
  return codingScoreboard(runs).map((r: CodingScoreRow) => ({
    key: r.key,
    model: baseName(r.model),
    settings: r.settings || '—',
    kit: r.kitVersion,
    build: scoreText(r.families.build),
    fix: scoreText(r.families.fix),
    all: scoreText(r.score),
    note: [`${r.runs} ${r.runs === 1 ? 'run' : 'runs'}`, r.cloud ? 'OpenRouter' : '', r.rental ? 'rental' : ''].filter(Boolean).join(' · '),
    oldKit: !!kitVersion && r.kitVersion !== kitVersion
  }))
}

/** The run going now, with "task 2 of 8" and the title of the task in progress. */
export function activeRunLine(state: CodingState | null, kit: CodingKit | null): { text: string; done: number; total: number } | null {
  const run = state?.activeId ? state.runs.find((r) => r.id === state.activeId) : undefined
  if (!run) return null
  const s = summarizeCodingRun(run)
  const current = run.items.find((i) => i.status === 'running')
  const title = current ? (kit?.tasks.find((t) => t.id === current.taskId)?.title ?? current.taskId) : null
  const index = current ? run.items.indexOf(current) + 1 : s.finished
  const stopping = state?.stopping ? (state.stopping === 'after' ? ' · stopping after this task' : ' · stopping') : ''
  return { text: `Task ${Math.min(index, s.total)} of ${s.total}${title ? `: ${title}` : ''}${stopping}`, done: s.finished, total: s.total }
}

/** A task's title from the kit, or its id. */
export const taskTitle = (kit: CodingKit | null, id: string): string => kit?.tasks.find((t) => t.id === id)?.title ?? id
