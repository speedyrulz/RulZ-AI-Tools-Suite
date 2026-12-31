// Everything the Runs list derives from /api/v1/runs and the live topics, as plain functions (tested).
import type { QueueInfo, QueueRow, RowRemote, RowState, RunRow } from './runTypes'
import type { Run } from './types'
import { etaText, groupInt, percentOf, wholePercent } from './format'
import { ownCountLabel, ownCountText } from './statusModel'
import { fleetKey, rowRemoteLine, type FleetTopic } from './remoteModel'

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

/** Where a run is or was. */
export type Place = 'pc' | 'vast' | 'salad'
export const PLACES: Record<Place, string> = { pc: 'This PC', vast: 'vast.ai', salad: 'SaladCloud' }

export interface Item {
  id: string
  group: GroupId
  name: string
  /** This PC or vast.ai */
  place: Place
  row: RunRow | null
  queue: QueueRow | null
  step: number | null
  total: number | null
  live: LiveBit | null
  /** What a queued run waits for, in words. */
  startsText: string
  /** A run on a vast.ai instance: how the relay stands (the `fleet` topic's, else the list's). */
  remote: RowRemote | null
}

export function placeKind(row: Pick<RunRow, 'where'>): Place {
  const place = row.where?.place ?? ''
  return /vast/i.test(place) ? 'vast' : /salad/i.test(place) ? 'salad' : 'pc'
}

export function placeText(row: Pick<RunRow, 'where'>): string {
  return PLACES[placeKind(row)]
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

/**
 * A running vast.ai row with the `fleet` topic's numbers laid over it (the list's rev leaves those out). Other rows,
 * and a fleet row the topic does not know, stay as they are.
 */
export function overlayFleet(rows: RunRow[], fleet: FleetTopic | null | undefined): { row: RunRow; live: LiveBit | null; remote: RowRemote | null }[] {
  return rows.map((row) => {
    if (row.kind !== 'fleet') return { row, live: null, remote: null }
    const f = row.state === 'running' ? fleet?.runs?.[row.id] : undefined
    if (!f) return { row, live: null, remote: row.remote ?? null }
    const total = f.total ?? row.total
    const step = f.step ?? row.step
    return {
      row: { ...row, step, total },
      live: { frac: step != null && total ? Math.min(1, step / total) : null, etaSeconds: f.eta, setup: false, setupFrac: null, stage: f.stage },
      remote: { instance: f.instance, label: f.label, connection: f.connection, capability: f.capability, stale_since: f.stale_since }
    }
  })
}

/** The Trainer's reason a run did not start, without its own "Not started:" (the text around it says that). */
export const startError = (why: string): string => {
  const t = why.replace(/^(Not started|Could not start):\s*/, '')
  return t.charAt(0).toUpperCase() + t.slice(1) + (/[.!?]$/.test(t) ? '' : '.')
}

/** The first waiting run of a paused queue that could not start, and why; null when none failed. (Someone may have paused the
 *  queue since, so the page does not say that the run is what paused it.) */
export function queueStopped(queue: QueueInfo | null): { name: string; why: string } | null {
  if (!queue?.paused) return null
  const q = [...queue.waiting].sort((a, b) => a.position - b.position).find((w) => w.error)
  return q?.error ? { name: q.label || q.job, why: startError(q.error) } : null
}

/** "Starts when elena_v3 ends, in about 3 h 05 min", "Starts after the one above", "Queue paused". */
export function startsText(q: QueueRow, queue: QueueInfo, current: Run | null): string {
  if (queue.paused) return q.error ? `Could not start. ${startError(q.error)}` : 'The queue is paused'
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

export function buildItems(rows: RunRow[], queue: QueueInfo | null, current: Run | null, fleet?: FleetTopic | null): Item[] {
  const fleeted = overlayFleet(rows, fleet)
  const out: Item[] = overlayLive(fleeted.map((f) => f.row), current).map(({ row, live }, i) => ({
    id: row.id, group: groupOf(row.state), name: row.name || row.job, place: placeKind(row), row, queue: null,
    step: row.step, total: row.total, live: live ?? fleeted[i].live, startsText: '', remote: fleeted[i].remote
  }))
  if (queue) {
    for (const q of [...queue.waiting].sort((a, b) => a.position - b.position)) {
      out.push({
        id: q.id, group: 'queued', name: q.label || q.job, place: 'pc', row: null, queue: q, step: null, total: q.steps,
        live: null, startsText: startsText(q, queue, current), remote: null
      })
    }
  }
  return out
}

export interface Filter {
  chip: ChipId
  place: 'all' | Place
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
  const own = it.group !== 'queued' && it.row?.state === 'running' ? ownCountText(it.live?.stage, it.step, it.total) : null
  if (own) return own
  if (it.step == null && it.total == null) return '-'
  if (it.group === 'queued') return it.total != null ? `${groupInt(it.total)} steps` : '-'
  const s = groupInt(it.step ?? 0)
  return it.total != null && it.total > 0 ? `${s} of ${groupInt(it.total)}` : s
}

/** Percent for the row's bar: the live fraction, else step over total. */
export function percentText(it: Item): number | null {
  if (it.row?.state === 'running' && ownCountLabel(it.live?.stage)) return null
  if (it.live && it.live.frac != null && !it.live.setup) return wholePercent(it.live.frac)
  return percentOf(it.step, it.total)
}

/** One line under the name: what the row is, in words. */
export function subLine(it: Item, now: number = Date.now() / 1000): { icon: 'clock' | 'stop' | 'error' | 'layers' | 'none'; text: string; tone: 'next' | 'err' | '' }[] {
  const out: { icon: 'clock' | 'stop' | 'error' | 'layers' | 'none'; text: string; tone: 'next' | 'err' | '' }[] = []
  if (it.group === 'queued') {
    out.push(it.queue?.error ? { icon: 'error', text: 'Could not start', tone: 'err' } : { icon: 'clock', text: it.startsText, tone: 'next' })
    return out
  }
  const r = it.row!
  if (it.remote && (r.state === 'running' || it.remote.connection === 'instance_gone')) {
    const l = rowRemoteLine(it.remote, now)
    out.push({ icon: l.tone === 'ok' ? 'none' : l.tone === 'warn' ? 'clock' : 'error', text: l.text, tone: l.tone === 'err' ? 'err' : '' })
  }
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

/** Ids of the shown items that can be ticked (records and job folders; queued runs are not records). */
export function tickable(items: Item[]): Item[] {
  // (a run on a vast.ai instance too since 4.149.0: Remove forgets its record; a queued one is not a run yet)
  return items.filter((it) => it.row != null)
}

/** A run that Remove leaves in the list: one that is running. A vast.ai run whose instance is gone is not running any
 *  more, whatever its record says: the Fleet settles it when it is forgotten. */
export function staysRunning(it: Item): boolean {
  if (it.row?.state !== 'running') return false
  return !(it.row.kind === 'fleet' && it.remote?.connection === 'instance_gone')
}

/** A run that the Fleet of vast.ai has on record. (SaladCloud's has kind "fleet" too while it goes, and becomes a saved run by itself.) */
export const isFleetRun = (it: Item): boolean => it.row?.kind === 'fleet' && it.place !== 'salad'

/** A ticked run as the Remove dialog needs it; a vast.ai run carries its Fleet record key. */
export function removeItem(it: Item): RemoveItem {
  return { id: it.id, name: it.name, running: staysRunning(it), ...(isFleetRun(it) ? { fleet: fleetKey(it.id) } : {}), ...(it.place === 'salad' ? { salad: true } : {}) }
}

// ---------------------------------------------------------------- Remove from the list (POST /runs/remove)

/** A ticked run as the Remove dialog needs it. */
export interface RemoveItem { id: string; name: string; running: boolean; /** a run on a vast.ai instance: its Fleet record key */ fleet?: string; /** a run of SaladCloud: its files are never deleted from here */ salad?: boolean }

/** Fleet record keys one request takes (fleetroutes.KEYS_MAX): forget and remove go 50 at a time. */
export const FLEET_KEYS_MAX = 50
/** The server's answer: how many left the list, and the ones it left with its reason. */
export interface RemoveAnswer { ok: boolean; removed: number; skipped?: { id: string; why: string }[] }

/** The most ids the server takes in one request (actions.REMOVE_MAX). */
export const REMOVE_MAX = 2000

/** The ids in requests the server takes: a list longer than its limit goes in several, in order. */
export function removeBatches(ids: string[], size: number = REMOVE_MAX): string[][] {
  const out: string[][] = []
  for (let i = 0; i < ids.length; i += size) out.push(ids.slice(i, i + size))
  return out
}

export const removedText = (n: number): string => `${n} ${n === 1 ? 'run is' : 'runs are'} removed from the list.`

/** The runs the server left, by the names the list shows (never the id), the first three spelled out. */
export function skippedText(skipped: { id: string; why: string }[], items: RemoveItem[]): string {
  if (!skipped.length) return ''
  const name = (id: string) => items.find((it) => it.id === id)?.name ?? 'A run'
  const shown = skipped.slice(0, 3).map((s) => `${name(s.id)}: ${s.why}`)
  const more = skipped.length - shown.length
  return `${skipped.length} ${skipped.length === 1 ? 'run stays' : 'runs stay'} in the list. ${shown.join(' ')}${more > 0 ? ` And ${more} more.` : ''}`
}

// ---- Remove with the files (POST /runs/remove-plan, then /runs/remove {"files": true, "plan"}; since 4.137.0)

/** What Remove with the files would do to one run. `delete`: its job folder goes; `keep`: it has one that stays, with
 *  the reason; `none`: it has no folder of its own on that machine; `skip`: the run itself stays in the list. */
export interface RemovePlanRow { id: string; files: 'delete' | 'keep' | 'none' | 'skip'; why: string; bytes: number; recycle: boolean; token: string }
export interface RemovePlan { runs: RemovePlanRow[]; folders: number; bytes: number; disposal: 'recycle' | 'permanent' | 'mixed' | 'none' }
export interface RemoveFilesAnswer extends RemoveAnswer { failed?: { id: string; why: string }[]; deleted?: { folders: number; bytes: number; recycled: number } }

/** Runs sent in one request when their folders are deleted: small, so the dialog can say how far it is. */
export const REMOVE_FILES_BATCH = 20

/** Several plans (a list longer than one request takes) as one. */
export function mergePlans(plans: RemovePlan[]): RemovePlan {
  const runs = plans.flatMap((p) => p.runs)
  const kinds = new Set(plans.map((p) => p.disposal).filter((d) => d !== 'none'))
  return {
    runs, folders: plans.reduce((n, p) => n + p.folders, 0), bytes: plans.reduce((n, p) => n + p.bytes, 0),
    disposal: kinds.size === 0 ? 'none' : kinds.size > 1 ? 'mixed' : [...kinds][0]
  }
}

const folders = (n: number): string => `${n} job ${n === 1 ? 'folder' : 'folders'}`

/** Where the deleted folders go, in the words the dialog shows before the press. */
export function disposalText(d: RemovePlan['disposal']): string {
  if (d === 'recycle') return 'They go to the Recycle Bin of the PC that runs RulZ AI Trainer: restore them from there. Windows deletes a folder for good when it is larger than the Recycle Bin\'s limit.'
  if (d === 'mixed') return 'Those on a network drive are deleted for good; the others go to the Recycle Bin of the PC that runs RulZ AI Trainer.'
  if (d === 'permanent') return 'They are deleted for good: there is no Recycle Bin for them on the machine that runs RulZ AI Trainer.'
  return ''
}

/** The plan in sentences: what is deleted, then each group of runs whose files stay, with the server's reason. */
export function planLines(plan: RemovePlan, size: (bytes: number) => string): { deletes: string; kept: string[] } {
  const deletes = plan.folders
    ? `${folders(plan.folders)} (${size(plan.bytes)}) will be deleted with everything in them: the checkpoints (the trained LoRA files), the sample and probe pictures, the saved training state and the logs.`
    : 'None of these runs has files that can be deleted from here.'
  const kept: string[] = []
  const reasons = new Map<string, number>()
  for (const r of plan.runs) if (r.files === 'keep') reasons.set(r.why, (reasons.get(r.why) ?? 0) + 1)
  for (const [why, n] of reasons) kept.push(`${n} ${n === 1 ? 'run keeps its files' : 'runs keep their files'}. ${why}`)
  const none = plan.runs.filter((r) => r.files === 'none').length
  if (none) kept.push(`${none} ${none === 1 ? 'run has' : 'runs have'} no folder of ${none === 1 ? 'its' : 'their'} own any more (it is gone, or holds a later run): only the list entry goes.`)
  return { deletes, kept }
}

/** What happened to the files, for the toast after the press. */
export function deletedText(d: { folders: number; bytes: number; recycled: number } | undefined, size: (bytes: number) => string): string {
  if (!d || !d.folders) return ''
  // (Windows reports success too when it deleted a folder for good because it was larger than the bin's limit: no promise)
  const bin = d.recycled === 0 ? '' : d.recycled === d.folders ? ` Look in the Recycle Bin: ${d.folders === 1 ? 'it is' : 'they are'} there unless Windows found ${d.folders === 1 ? 'it' : 'one'} too large for it.` : ` ${d.recycled} of them went by way of the Recycle Bin.`
  return `${folders(d.folders)} (${size(d.bytes)}) ${d.folders === 1 ? 'was' : 'were'} deleted.${bin}`
}
