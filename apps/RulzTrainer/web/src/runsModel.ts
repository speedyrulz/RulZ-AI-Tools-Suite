// Everything the Runs list derives from /api/v1/runs and the live topics, as plain functions (tested).
import type { QueueInfo, QueueRow, RowState, RunRow } from './runTypes'
import type { Run } from './types'
import { etaText, groupInt, percentOf } from './format'

export type GroupId = 'running' | 'queued' | 'finished' | 'problem'
export type ChipId = 'all' | GroupId

export const GROUPS: { id: GroupId; title: string }[] = [
  { id: 'running', title: 'Running' },
  { id: 'queued', title: 'Queued' },
  { id: 'finished', title: 'Finished' },
  { id: 'problem', title: 'Stopped or failed' }
]

export function groupOf(state: RowState): GroupId {
  return state === 'running' ? 'running' : state === 'finished' ? 'finished' : 'problem'
}

/** The live job's progress laid over its row (the `current` topic, not the list's rev). */
export interface LiveBit {
  frac: number | null
  etaSeconds: number | null
  setup: boolean
  setupFrac: number | null
  stage: string | null
}

export interface Item {
  id: string
  group: GroupId
  name: string
  /** This PC or vast.ai */
  place: 'pc' | 'vast'
  row: RunRow | null
  queue: QueueRow | null
  step: number | null
  total: number | null
  live: LiveBit | null
  /** What a queued run waits for, in words. */
  startsText: string
}

export function placeKind(row: RunRow): 'pc' | 'vast' {
  return /vast/i.test(row.where?.place ?? '') ? 'vast' : 'pc'
}

export function placeText(row: RunRow): string {
  return /vast/i.test(row.where?.place ?? '') ? 'vast.ai' : 'This PC'
}

/** Lay the live job's numbers over the row with the same id. Returns a new row object only for that one. */
export function overlayLive(rows: RunRow[], current: Run | null): { row: RunRow; live: LiveBit | null }[] {
  return rows.map((row) => {
    if (!current || !current.id || current.id !== row.id || current.state === 'idle') return { row, live: null }
    const merged: RunRow = {
      ...row,
      step: current.step ?? row.step,
      total: current.total ?? row.total,
      state: current.state === 'running' ? 'running' : row.state
    }
    return {
      row: merged,
      live: row.state === 'running' || current.state === 'running'
        ? { frac: current.frac, etaSeconds: current.eta_seconds, setup: current.setup, setupFrac: current.setup_frac, stage: current.stage }
        : null
    }
  })
}

/** "Starts when elena_v3 ends, in about 3 h 05 min", "Starts after the one above", "Queue paused". */
export function startsText(q: QueueRow, queue: QueueInfo, current: Run | null): string {
  if (queue.paused) return 'The queue is paused'
  const live = current && current.state === 'running' ? current : null
  if (q.position > 0) {
    const prev = queue.waiting.find((w) => w.position === q.position - 1)
    return `Starts after ${prev ? prev.label || prev.job : 'the one above'}`
  }
  if (live) {
    const eta = etaText(live.eta_seconds)
    return `Starts when ${live.job} ends${eta ? `, in about ${eta}` : ''}`
  }
  return 'Starts as soon as the GPU is free'
}

export function buildItems(rows: RunRow[], queue: QueueInfo | null, current: Run | null): Item[] {
  const out: Item[] = overlayLive(rows, current).map(({ row, live }) => ({
    id: row.id, group: groupOf(row.state), name: row.name || row.job, place: placeKind(row), row, queue: null,
    step: row.step, total: row.total, live, startsText: ''
  }))
  if (queue) {
    for (const q of [...queue.waiting].sort((a, b) => a.position - b.position)) {
      out.push({
        id: q.id, group: 'queued', name: q.label || q.job, place: 'pc', row: null, queue: q, step: null, total: q.steps,
        live: null, startsText: startsText(q, queue, current)
      })
    }
  }
  return out
}

export interface Filter {
  chip: ChipId
  place: 'all' | 'pc' | 'vast'
  q: string
}

export const NO_FILTER: Filter = { chip: 'all', place: 'all', q: '' }

export function searchText(it: Item): string {
  const r = it.row
  const parts = [it.name, r?.job ?? it.queue?.job ?? '', r?.model ?? it.queue?.model ?? '', r?.adapter ?? it.queue?.adapter ?? '', r?.where.detail ?? '', r?.state ?? 'queued', r?.experiment?.name ?? '']
  return parts.join(' ').toLowerCase()
}

export function applyFilter(items: Item[], f: Filter): Item[] {
  const q = f.q.trim().toLowerCase()
  return items.filter((it) => {
    if (f.chip !== 'all' && it.group !== f.chip) return false
    if (f.place !== 'all' && it.place !== f.place) return false
    if (q && !searchText(it).includes(q)) return false
    return true
  })
}

export function chipCounts(items: Item[]): Record<ChipId, number> {
  const c: Record<ChipId, number> = { all: 0, running: 0, queued: 0, finished: 0, problem: 0 }
  items.forEach((it) => {
    c.all += 1
    c[it.group] += 1
  })
  return c
}

export function groupItems(items: Item[]): { id: GroupId; title: string; items: Item[] }[] {
  return GROUPS.map((g) => ({ ...g, items: items.filter((it) => it.group === g.id) })).filter((g) => g.items.length > 0)
}

export interface StateLook {
  label: string
  icon: 'play' | 'clock' | 'check' | 'stop' | 'error'
  cls: string
}

/** Every state carries a word and an icon (never a colour alone). */
export function stateLook(item: Item): StateLook {
  if (item.group === 'queued') return { label: 'Queued', icon: 'clock', cls: '' }
  const r = item.row!
  if (r.state === 'running') return { label: 'Running', icon: 'play', cls: 'rz-badge--ok' }
  if (r.state === 'finished') return { label: 'Finished', icon: 'check', cls: '' }
  if (r.state === 'failed') return { label: 'Failed', icon: 'error', cls: 'rz-badge--danger' }
  return { label: r.interrupted ? 'Interrupted' : 'Stopped', icon: 'stop', cls: 'rz-badge--warn' }
}

export function stepsText(it: Item): string {
  if (it.step == null && it.total == null) return '-'
  if (it.group === 'queued') return it.total != null ? `${groupInt(it.total)} steps` : '-'
  const s = groupInt(it.step ?? 0)
  return it.total != null && it.total > 0 ? `${s} of ${groupInt(it.total)}` : s
}

/** Percent for the row's bar: the live fraction, else step over total. */
export function percentText(it: Item): number | null {
  if (it.live && it.live.frac != null && !it.live.setup) return Math.round(it.live.frac * 100)
  return percentOf(it.step, it.total)
}

/** One line under the name: what the row is, in words. */
export function subLine(it: Item): { icon: 'clock' | 'stop' | 'error' | 'layers' | 'none'; text: string; tone: 'next' | 'err' | '' }[] {
  const out: { icon: 'clock' | 'stop' | 'error' | 'layers' | 'none'; text: string; tone: 'next' | 'err' | '' }[] = []
  if (it.group === 'queued') {
    out.push({ icon: 'clock', text: it.startsText, tone: 'next' })
    return out
  }
  const r = it.row!
  if (r.state === 'failed') out.push({ icon: 'error', text: r.error || 'Ended by an error', tone: 'err' })
  else if (r.state === 'stopped') {
    out.push({
      icon: 'stop',
      text: r.interrupted ? `Interrupted at step ${groupInt(r.step ?? 0)}: the WebUI or the PC stopped under it` : `Stopped at step ${groupInt(r.step ?? 0)}${r.total ? ` of ${groupInt(r.total)}` : ''}`,
      tone: ''
    })
  } else if (r.model) out.push({ icon: 'none', text: r.model, tone: '' })
  if (r.experiment) out.push({ icon: 'layers', text: r.experiment.arm ? `${r.experiment.name}, ${r.experiment.arm}` : r.experiment.name, tone: '' })
  return out
}

/** Best likeness text parts: bold score and "at step N", or a placeholder that says when it comes. */
export function bestText(it: Item): { score: string; at: string; note: string } {
  if (it.group === 'queued') return { score: '', at: '', note: 'Not started' }
  const r = it.row!
  if (r.best) return { score: r.best.score.toFixed(1), at: `at ${groupInt(r.best.step)}`, note: '' }
  if (r.state === 'running') return { score: '', at: '', note: 'Appears with the first probe' }
  return { score: '', at: '', note: 'Not measured' }
}

/** Move a queue entry in a list of waiting ids: the position it should have afterwards. */
export function moveTarget(position: number, delta: number, count: number): number | null {
  const to = position + delta
  return to < 0 || to >= count ? null : to
}

/** Ids of the shown items that can be ticked (records and job folders; queued runs are not records). */
export function tickable(items: Item[]): Item[] {
  return items.filter((it) => it.row != null)
}
