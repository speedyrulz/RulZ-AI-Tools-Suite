// Phase 6: the Fleet queue (docs/new-ui-contract-p6-fleet.md) as plain functions and the calls to its routes (tested).
import { getJson, sendJson } from './api'
import type { KeyHolder } from './remoteModel'
import { queueStopText, type Destination, type QueueStop } from './gpusModel'

export interface FleetEntry {
  id: string
  job: string
  /** The instance it is pinned to (none: any). */
  instance?: number | null
  group?: string | null
  race_rows?: number | null
  steps?: number | null
  preset?: string | null
  set?: string[] | string | null
  push?: string[] | null
  label?: string | null
  refused_by?: unknown
  sent_to?: unknown
  uncertain_on?: unknown
  send?: unknown
  uploads?: number | null
  position: number
  config?: { steps?: number | null }
}

export interface FleetQueueInstance {
  id: number
  label: string | null
  gpu: string | null
  dph: number | null
  state: string
  accept: boolean
  own_queue: unknown
  /** The run that could not start and paused the instance's own queue (since 5.37.0). */
  queue_stopped?: QueueStop | null
}

export interface FleetQueue {
  paused: boolean
  waiting: FleetEntry[]
  starting: unknown[]
  recent: { job?: string; error?: string; [k: string]: unknown }[]
  instances: FleetQueueInstance[]
  by_instance: Record<string, string[]>
  looking: boolean
  looked: number | null
}

export interface PlanEntry {
  id: string
  job: string
  instance?: number | null
  group?: string | null
  race_rows?: number | null
  steps?: number | null
  set?: string[] | string | null
  push?: string[] | null
  uploads?: number | null
}

export interface PlanUpload {
  path: string
  size: number
  kind: string
}

export interface FleetPlan {
  plan: string
  entries: PlanEntry[]
  uploads: PlanUpload[]
  upload_bytes: number
  upload_text: string
  needs_confirm: boolean
  uploads_hash: string
}

export interface FleetPastRun {
  key: string
  job: string
  instance: number | null
  gpu: string | null
  state: string
  step: number | null
  total: number | null
  best: number | null
  ended: number | null
  has_files: boolean
  downloaded: boolean
  downloading: boolean
}

export interface RemovePlanRun {
  key: string
  job: string
  instance: number | null
  folder: string
  mb: number
  skip: string
}

export interface RemovePlan {
  runs: RemovePlanRun[]
  total_mb: number
  plan_hash: string
}

export type PlanSource = { source: 'draft'; id: string; rev: number } | { source: 'run'; run: string } | { source: 'file'; path: string }

export interface PlanOptions {
  job?: string
  /** KEY=VALUE changes, one per line. */
  set?: string
  instance?: number | null
  push?: string[]
  split?: boolean
  parts?: number
}

const API = '/api/v1/fleet'

export const fleetCalls = {
  queue: (): Promise<FleetQueue> => getJson<FleetQueue>(`${API}/queue`),
  pause: (): Promise<FleetQueue> => sendJson('POST', `${API}/queue/pause`),
  resume: (): Promise<FleetQueue> => sendJson('POST', `${API}/queue/resume`),
  clear: (keys: KeyHolder, expect: number): Promise<{ cleared: number } & FleetQueue> =>
    keys.run((start_key) => sendJson('POST', `${API}/queue/clear`, { confirm: true, expect, start_key })),
  move: (keys: KeyHolder, id: string, delta: number): Promise<FleetQueue> =>
    keys.run((start_key) => sendJson('POST', `${API}/queue/entries/${encodeURIComponent(id)}/move`, { delta, start_key })),
  remove: (keys: KeyHolder, id: string): Promise<FleetQueue> =>
    keys.run((start_key) => sendJson('POST', `${API}/queue/entries/${encodeURIComponent(id)}/remove`, { start_key })),
  plan: (src: PlanSource, o: PlanOptions): Promise<FleetPlan> => sendJson('POST', `${API}/queue/plan`, planBody(src, o)),
  add: (keys: KeyHolder, plan: FleetPlan): Promise<{ queued: string[]; notes?: string[] } & FleetQueue> =>
    keys.run((start_key) =>
      sendJson('POST', `${API}/queue/add`, plan.needs_confirm
        ? { plan: plan.plan, uploads_hash: plan.uploads_hash, confirm_uploads: true, start_key }
        : { plan: plan.plan, start_key })),
  pastRuns: (): Promise<{ runs: FleetPastRun[] }> => getJson(`${API}/runs?limit=200`),
  download: (keys: KeyHolder, key: string, kinds: string[], to: Destination = 'pc'): Promise<{ job: string }> =>
    keys.run((start_key) => sendJson('POST', `${API}/runs/${encodeURIComponent(key)}/download`, to === 'pc' ? { kinds, start_key } : { kinds, to, start_key })),
  report: (keys: KeyHolder, key: string): Promise<{ job: string }> =>
    keys.run((start_key) => sendJson('POST', `${API}/runs/${encodeURIComponent(key)}/report`, { start_key })),
  forget: (keys: KeyHolder, key: string): Promise<unknown> =>
    keys.run((start_key) => sendJson('POST', `${API}/runs/${encodeURIComponent(key)}/forget`, { start_key })),
  /** Forget many records at once (since 4.149.0; at most 50 keys a call): their downloaded files stay. */
  forgetMany: (holder: KeyHolder, keys: string[]): Promise<{ forgot: string[]; failed: string[] }> =>
    holder.run((start_key) => sendJson('POST', `${API}/runs/forget`, { keys, start_key })),
  removePlan: (keys: string[]): Promise<RemovePlan> => sendJson('POST', `${API}/runs/remove-plan`, { keys }),
  removeRuns: (holder: KeyHolder, keys: string[], planHash: string): Promise<{ removed: { key: string; job: string; mb: number; binned: boolean; had_files: boolean }[]; failed: string[]; binned_mb?: number; deleted_mb?: number }> =>
    holder.run((start_key) => sendJson('POST', `${API}/runs/remove`, { keys, confirm: true, plan_hash: planHash, start_key })),
  job: (id: string): Promise<{ id: string; kind: string; state: 'going' | 'done' | 'failed'; message: string; result: unknown }> => getJson(`${API}/jobs/${encodeURIComponent(id)}`)
}

/** The body of POST /fleet/queue/plan: only what the person filled in. */
export function planBody(src: PlanSource, o: PlanOptions): Record<string, unknown> {
  const b: Record<string, unknown> = { ...src }
  if (o.job?.trim()) b.job = o.job.trim()
  const set = (o.set ?? '').split('\n').map((l) => l.trim()).filter(Boolean)
  if (set.length) b.set = set
  if (o.instance) b.instance = o.instance
  const push = (o.push ?? []).map((p) => p.trim()).filter(Boolean)
  if (push.length) b.push = push
  if (o.split) {
    b.split = true
    if (o.parts) b.parts = o.parts
  }
  return b
}

// ---------------------------------------------------------------- the queue as the page lists it

export interface QueueGroup {
  /** "any" or the instance id. */
  id: string
  title: string
  detail: string
  entries: FleetEntry[]
  /** The instance is off, gone or does not accept queued runs. */
  note: string
}

export const entryName = (e: FleetEntry): string => e.label || e.job

export function entrySteps(e: FleetEntry): number | null {
  return e.steps ?? e.config?.steps ?? null
}

/** The waiting runs grouped as the server says (`by_instance`): any instance first, then each instance with something waiting. A run
 *  tied to an instance that was taken out of the Fleet is in none of the server's groups: it gets its instance's own, so it can be removed. */
export function groupQueue(q: FleetQueue): QueueGroup[] {
  const byId = new Map(q.waiting.map((e) => [e.id, e]))
  const pick = (ids: string[] | undefined): FleetEntry[] =>
    (ids ?? []).map((i) => byId.get(i)).filter((e): e is FleetEntry => !!e).sort((a, b) => a.position - b.position)
  const out: QueueGroup[] = []
  const any = pick(q.by_instance.any)
  if (any.length) out.push({ id: 'any', title: 'Any instance', detail: 'The first free instance takes it', entries: any, note: '' })
  for (const i of q.instances) {
    const entries = pick(q.by_instance[String(i.id)])
    if (!entries.length && !i.queue_stopped) continue // (nothing of ours waits there, but its own queue needs the person)
    const note = i.state === 'gone' ? 'This instance is gone: these will not start.' : i.state === 'off' ? 'This instance is off.' : i.queue_stopped ? `${queueStopText(i.queue_stopped)}${entries.length ? ' These wait until that is solved.' : ''}` : !i.accept ? 'This instance does not take queued runs now.' : ''
    out.push({ id: String(i.id), title: i.label ? `Instance ${i.id}, ${i.label}` : `Instance ${i.id}`, detail: [i.gpu, i.dph != null ? `$${i.dph.toFixed(2)}/h` : '', i.state].filter(Boolean).join(' · '), entries, note })
  }
  const placed = new Set(out.flatMap((g) => g.entries.map((e) => e.id)))
  const left = q.waiting.filter((e) => !placed.has(e.id))
  for (const id of new Set(left.map((e) => String(e.instance ?? '')))) {
    const entries = left.filter((e) => String(e.instance ?? '') === id).sort((a, b) => a.position - b.position)
    out.push({ id: `out:${id}`, title: `Instance ${id}`, detail: 'not in the Fleet', entries, note: 'This instance was taken out of the Fleet: these will not start.' })
  }
  return out
}

/** The change of position that puts `id` where `target` is, in the whole waiting list (the server moves by a delta). */
export function deltaTo(waiting: FleetEntry[], id: string, target: string): number | null {
  const sorted = [...waiting].sort((a, b) => a.position - b.position)
  const from = sorted.findIndex((e) => e.id === id)
  const to = sorted.findIndex((e) => e.id === target)
  if (from < 0 || to < 0 || from === to) return null
  return to - from
}

/** One step up or down inside the entry's own group: the delta that swaps it with its neighbour there, or null at the end. */
export function stepDelta(waiting: FleetEntry[], group: FleetEntry[], id: string, dir: -1 | 1): number | null {
  const i = group.findIndex((e) => e.id === id)
  const n = group[i + dir]
  return i < 0 || !n ? null : deltaTo(waiting, id, n.id)
}

export function entryLine(e: FleetEntry): string {
  const parts: string[] = []
  const steps = entrySteps(e)
  if (steps != null) parts.push(`${steps.toLocaleString('en-US')} steps`)
  if (e.group) parts.push(e.race_rows ? `race part of ${e.group}` : `part of ${e.group}`)
  const sets = Array.isArray(e.set) ? e.set : e.set ? [e.set] : []
  if (sets.length) parts.push(`${sets.length} changed ${sets.length === 1 ? 'setting' : 'settings'}`)
  if (e.push?.length) parts.push(`sends ${e.push.length} ${e.push.length === 1 ? 'folder' : 'folders'}`)
  if (e.uploads) parts.push(`${e.uploads} ${e.uploads === 1 ? 'file' : 'files'} to upload`)
  return parts.join(' · ')
}

export function refusedText(e: FleetEntry): string {
  const r = e.refused_by
  if (!r) return ''
  if (typeof r === 'string') return `Refused by ${r}`
  if (Array.isArray(r)) return r.length ? `Refused by ${r.join(', ')}` : ''
  if (typeof r === 'object') {
    const ks = Object.keys(r as object)
    return ks.length ? `Refused by instance ${ks.join(', ')}` : ''
  }
  return ''
}

export function clearBlocked(q: FleetQueue | null): string {
  if (!q) return 'The queue is not loaded yet'
  return q.waiting.length === 0 ? 'Nothing is waiting' : ''
}

/** "6 files and folders, 12.3 GB" is the server's text; a plan with more than one entry says how many runs it adds. */
export function planSummary(p: FleetPlan): string {
  const n = p.entries.length
  const runs = `${n} ${n === 1 ? 'run' : 'runs'} will be added to the Fleet queue`
  return p.uploads.length ? `${runs}, and ${p.upload_text} of this PC will be uploaded first.` : `${runs}.`
}

export function removePlanSummary(p: RemovePlan): { removable: RemovePlanRun[]; skipped: RemovePlanRun[]; mb: number } {
  const removable = p.runs.filter((r) => !r.skip)
  return { removable, skipped: p.runs.filter((r) => r.skip), mb: removable.reduce((n, r) => n + (r.mb || 0), 0) }
}
