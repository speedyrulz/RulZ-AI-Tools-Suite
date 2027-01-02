import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { AppLink } from './components'
import { Ring } from './Rail'
import { navigate } from './nav'
import * as I from './icons'
import { useSnapshot } from './store'
import { useFleetTopic, useRunsList } from './useRuns'
import { useFleetQueue } from './useFleetQueue'
import { FleetQueue } from './FleetQueue'
import { SendStrip } from './SendProgress'
import { DownloadKindsDialog } from './RemoteDialogs'
import { ForgetRunDialog, RemoveFleetRunsDialog } from './FleetDialogs'
import { fleetCalls } from './fleetQueueModel'
import { watchReport } from './fleetJobs'
import { ownCountLabel } from './statusModel'
import { connectionLook, fleetKey, KeyHolder, onSalad, worded } from './remoteModel'
import { useMedia, PHONE_QUERY } from './useMedia'
import { CheckBox, MenuItem, PopMenu, StateBadge } from './ui'
import { ApiError, getJson, sendJson } from './api'
import { toast } from './toast'
import { useKept } from './kept'
import { ClearQueueDialog, QueueAgainDialog, RemoveDialog, RemoveWaitingDialog, RenameDialog } from './RunDialogs'
import { useLocalViewer } from './useDatasets'
import { followImport, importCalls, LOCAL_ONLY_TEXT, type ImportJob } from './runsParityModel'
import { openRunInTrain } from './trainActions'
import { COMPARE_READY, compareHref, runHref } from './route'
import { MAX_RUNS } from './compareModel'
import type { RaceParts } from './useCompare'
import { etaText, whenText } from './format'
import {
  applyFilter, bestText, buildItems, ChipId, chipCounts, Filter, groupItems, GroupId, Item, isFleetRun, NO_FILTER, percentText, placeText,
  queueStopped, removeItem, stateLook, staysRunning, stepsText, subLine, tickable
} from './runsModel'

const CHIPS: { id: ChipId; label: string }[] = [
  { id: 'all', label: 'All' }, { id: 'running', label: 'Running' }, { id: 'queued', label: 'Queued' },
  { id: 'finished', label: 'Finished' }, { id: 'problem', label: 'Stopped or failed' }
]

/** What the Runs page does to a past or running run on a vast.ai instance (its menu). */
type FleetAct = 'download' | 'report' | 'forget' | 'remove'

/** The relay's connection of a vast.ai row, when it is not simply live. */
function ConnBadge({ item }: { item: Item }) {
  const r = item.remote
  if (!r || r.connection === 'live' || (item.row?.state !== 'running' && r.connection !== 'instance_gone')) return null
  const l = connectionLook(r.connection, { stale_since: r.stale_since, since: item.row?.started ?? null })
  const Icon = { play: I.Play, clock: I.Clock, error: I.Error, stop: I.Stop }[l.icon]
  return <span className={`rz-badge rz-badge--sm ${l.cls} rn-conn`}><Icon className="rz-icon" aria-hidden />{worded(l.label, onSalad(r))}</span>
}

const PARTS_FRESH_MS = 15000

const SUB_ICON = { clock: I.Clock, stop: I.Stop, error: I.Error, layers: I.Layers } as const

function SubLine({ item }: { item: Item }) {
  const parts = subLine(item)
  if (!parts.length) return null
  return (
    <div className="rn-sub">
      {parts.map((p, i) => {
        const Icon = p.icon === 'none' ? null : SUB_ICON[p.icon]
        return (
          <span key={i} className={p.tone === 'next' ? 'rn-sub--next' : p.tone === 'err' ? 'rn-sub--err' : undefined}>
            {Icon && <Icon className="rz-icon" aria-hidden />}
            <span className="rn-sub__t">{p.text}</span>
          </span>
        )
      })}
    </div>
  )
}

/** A running row's progress as a small ring: the share of the steps, the setup's share while it sets up, or a turning
 *  ring while the amount is not known (a counting stage, a setup with no share). The number is in the text beside it. */
function RowRing({ item }: { item: Item }) {
  const live = item.live
  const pct = percentText(item)
  const busy = (live?.setup && live.setupFrac == null) || !!ownCountLabel(live?.stage)
  const share = live?.setup ? (live.setupFrac ?? 0) : (pct ?? 0) / 100
  return <Ring bar={busy ? 'busy' : share} kind="running" label={live?.setup ? 'Setup progress' : 'Progress'} />
}

function Steps({ item }: { item: Item }) {
  const live = item.live
  const pct = percentText(item)
  if (item.row?.state === 'running') {
    const left = etaText(live?.etaSeconds)
    return (
      <div className="rn-prog">
        <RowRing item={item} />
        <div className="rn-prog__t">
          <div className="rn-num">{pct != null && !live?.setup && <b>{pct}%</b>} {stepsText(item)}</div>
          {left && <div className="rn-prog__left">{left} left</div>}
        </div>
      </div>
    )
  }
  return <span className={`rn-num${item.group === 'queued' ? ' rz-faint' : ''}`}>{stepsText(item)}</span>
}

/** The second line under a row's name: the adapter, where it runs and when it started (they were columns before 4.133.0). */
function MetaLine({ item }: { item: Item }) {
  const r = item.row
  const parts = [r?.adapter ?? item.queue?.adapter ?? '', [r ? placeText(r) : 'This PC', r?.where.detail ?? ''].filter(Boolean).join(', '), r?.started ? whenText(r.started) : '']
  return <div className="rn-meta">{parts.filter(Boolean).join(' · ')}</div>
}

function Best({ item }: { item: Item }) {
  const b = bestText(item)
  if (b.note) return <span className="rz-faint">{b.note}</span>
  return <span className="rn-best"><b>{b.score}</b> <span>{b.at}</span></span>
}

interface QueueOps {
  count: number
  busy: boolean
  move: (entry: string, to: number) => void
  remove: (entry: string) => void
  dragging: string | null
  setDragging: (e: string | null) => void
  /** The Fleet split parts of runs whose menu was opened (null: not a split part). */
  parts: Record<string, RaceParts | null>
  loadParts: (id: string) => void
}

function QueueButtons({ item, ops, handle }: { item: Item; ops: QueueOps; handle?: boolean }) {
  const q = item.queue
  if (!q) return null
  return (
    <span className="rn-qops">
      {handle && <span className="rn-grip" title="Drag to reorder" aria-hidden><I.GripVertical className="rz-icon" /></span>}
      <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Move ${item.name} up`} title="Move up" disabled={ops.busy || q.position <= 0} onClick={() => ops.move(q.entry, q.position - 1)}><I.ArrowUp className="rz-icon" aria-hidden /></button>
      <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Move ${item.name} down`} title="Move down" disabled={ops.busy || q.position >= ops.count - 1} onClick={() => ops.move(q.entry, q.position + 1)}><I.ArrowDown className="rz-icon" aria-hidden /></button>
      <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove ${item.name} from the queue`} title="Remove from the queue" disabled={ops.busy} onClick={() => ops.remove(q.entry)}><I.Trash className="rz-icon" aria-hidden /></button>
    </span>
  )
}

/** Run again, Continue and Queue again for a run, only the ones the server says it may. */
function RunMenu({ item, onQueueAgain, ops, onFleet }: { item: Item; onQueueAgain: (id: string) => void; ops: QueueOps; onFleet: (what: FleetAct, item: Item) => void }) {
  const act = item.row?.actions
  const fleet = isFleetRun(item)
  const race = !!item.row?.race
  // a part of a Fleet split can itself be a race: both actions then apply
  const split = ops.parts[item.id] ?? null
  const items: MenuItem[] = []
  if (race) items.push({ label: 'Compare configurations', icon: 'GitCompare', onClick: () => navigate(compareHref([item.id])) })
  const open = (mode: 'again' | 'continue') => { openRunInTrain(item.id, mode).then((why) => { if (why) toast(why, 'error') }) }
  if (act && (act.again || act.continue || act.queue_again)) {
    if (items.length) items.push({ sep: true, label: '' })
    if (act.again) items.push({ label: 'Run again', icon: 'Play', onClick: () => open('again') })
    if (act.continue) items.push({ label: 'Continue', icon: 'RotateCcw', onClick: () => open('continue') })
    if (act.queue_again) items.push({ label: 'Queue again', icon: 'ListPlus', onClick: () => onQueueAgain(item.id) })
  }
  if (fleet) {
    const running = item.row?.state === 'running'
    const gone = item.remote?.connection === 'instance_gone'
    if (items.length) items.push({ sep: true, label: '' })
    items.push(
      { label: 'Download now', icon: 'Download', disabled: gone, note: gone ? 'The instance is gone' : undefined, onClick: () => onFleet('download', item) },
      { label: 'Make report', icon: 'FileText', disabled: running, note: running ? 'Not while it is running' : undefined, onClick: () => onFleet('report', item) },
      { sep: true, label: '' },
      { label: 'Forget', icon: 'EyeOff', disabled: running, note: running ? 'Not while it is running' : undefined, onClick: () => onFleet('forget', item) },
      { label: 'Remove with downloaded files', icon: 'Trash', danger: true, disabled: running, note: running ? 'Not while it is running' : undefined, onClick: () => onFleet('remove', item) }
    )
  }
  // last, so that it appears below what the pointer is already on when the answer arrives
  if (split) {
    if (items.length) items.push({ sep: true, label: '' })
    items.push({
      label: 'Compare all parts', icon: 'GitCompare', onClick: () => navigate(compareHref(split.ids, item.id)),
      note: split.missing.length ? `${split.missing.length === 1 ? '1 part is' : `${split.missing.length} parts are`} not downloaded` : undefined
    })
  }
  // a finished saved run with no action of its own still has a menu: it may turn out to be a Fleet split part once it is opened
  const maybePart = item.row?.kind === 'history' && item.row.state !== 'running'
  if (!items.length && !maybePart) return null
  return <PopMenu label={`Actions for ${item.name}`} icon="More" items={items.length ? items : [{ label: 'No actions for this run', disabled: true }]} small onOpen={fleet ? undefined : () => ops.loadParts(item.id)} />
}

interface RowProps { item: Item; ticked: boolean; onTick: () => void; ops: QueueOps; onQueueAgain: (id: string) => void; onFleet: (what: FleetAct, item: Item) => void }

/** Would the row be drawn as it is now? Every live push builds the items again; a run that moved on (`live`) or whose line
 *  counts the minutes (`remote`) is always drawn again. The callbacks are not compared: they only reach refs and state setters. */
function sameRow(a: RowProps, b: RowProps): boolean {
  if (a.ticked !== b.ticked || a.item.live || b.item.live || a.item.remote || b.item.remote) return false
  if ((Object.keys(b.item) as (keyof Item)[]).some((k) => a.item[k] !== b.item[k])) return false
  if (a.ops.parts[a.item.id] !== b.ops.parts[b.item.id]) return false
  return !b.item.queue || (a.ops.busy === b.ops.busy && a.ops.count === b.ops.count && a.ops.dragging === b.ops.dragging)
}

const Row = memo(function Row(props: RowProps) {
  const { item, ops } = props
  const r = item.row
  const look = stateLook(item)
  const href = runHref(item.id)
  const q = item.queue
  return (
    <tr
      className={`rn-row${q && ops.dragging === q.entry ? ' rn-row--drag' : ''}`}
      data-id={item.id}
      data-ticked={props.ticked}
      draggable={!!q}
      onDragStart={q ? (e) => { e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', q.entry); ops.setDragging(q.entry) } : undefined}
      onDragEnd={q ? () => ops.setDragging(null) : undefined}
      onDragOver={q && ops.dragging ? (e) => e.preventDefault() : undefined}
      onDrop={q ? (e) => { e.preventDefault(); if (ops.dragging && ops.dragging !== q.entry) ops.move(ops.dragging, q.position); ops.setDragging(null) } : undefined}
      onClick={(e) => { if (!(e.target as HTMLElement).closest('a, button, input')) navigate(href) }}
    >
      <td>{r ? <CheckBox checked={props.ticked} onChange={props.onTick} label={`Tick ${item.name}`} /> : null}</td>
      <td>
        <AppLink href={href} className="rn-name">{item.name}</AppLink>
        <SubLine item={item} />
        <MetaLine item={item} />
      </td>
      <td><StateBadge look={look} /><ConnBadge item={item} /></td>
      <td className="rn-steps"><Steps item={item} /></td>
      <td><Best item={item} /></td>
      <td className="rn-act">{q ? <QueueButtons item={item} ops={ops} handle /> : <RunMenu item={item} onQueueAgain={props.onQueueAgain} ops={ops} onFleet={props.onFleet} />}</td>
    </tr>
  )
}, sameRow)

const Card = memo(function Card(props: RowProps) {
  const { item, ops } = props
  const r = item.row
  const href = runHref(item.id)
  const running = r?.state === 'running'
  const pct = percentText(item)
  const b = bestText(item)
  return (
    <div className="rn-card" data-id={item.id} data-ticked={props.ticked} onClick={(e) => { if (!(e.target as HTMLElement).closest('a, button, input')) navigate(href) }}>
      <div className="rn-card__top">
        {r && <CheckBox checked={props.ticked} onChange={props.onTick} label={`Tick ${item.name}`} />}
        <div className="rn-card__name">
          <AppLink href={href}>{item.name}</AppLink>
          <SubLine item={item} />
        </div>
        <StateBadge look={stateLook(item)} />
        <ConnBadge item={item} />
      </div>
      {running && (
        <div className="rn-prog">
          <RowRing item={item} />
          <div className="rn-prog__t">
            <div className="rn-num rn-card__prog">{pct != null && !item.live?.setup && <b>{pct}%</b>} <b>{ownCountLabel(item.live?.stage) ? '' : 'Step '}{stepsText(item)}</b></div>
            {item.live?.etaSeconds ? <div className="rn-prog__left">{etaText(item.live.etaSeconds)} left</div> : null}
          </div>
        </div>
      )}
      <dl className="rn-card__facts">
        <div><dt>Where</dt><dd>{r ? placeText(r) : 'This PC'}{r?.where.detail ? `, ${r.where.detail}` : ''}</dd></div>
        <div><dt>Best likeness</dt><dd>{b.note ? <span className="rz-faint">{b.note}</span> : <><b>{b.score}</b> {b.at}</>}</dd></div>
        <div><dt>Adapter</dt><dd>{r?.adapter ?? item.queue?.adapter ?? '-'}</dd></div>
        <div><dt>{item.group === 'queued' ? 'Steps' : 'Started'}</dt><dd>{item.group === 'queued' ? stepsText(item) : r?.started ? whenText(r.started) : 'Not started'}</dd></div>
      </dl>
      {item.queue ? <QueueButtons item={item} ops={ops} /> : <RunMenu item={item} onQueueAgain={props.onQueueAgain} ops={ops} onFleet={props.onFleet} />}
    </div>
  )
}, sameRow)

const EMPTY_TICKS: Set<string> = new Set()

export function RunsPage() {
  const { data, error, loaded, reload } = useRunsList()
  const snap = useSnapshot()
  const phone = useMedia(PHONE_QUERY)
  // the filter, the ticks and the folded groups come back when the page is shown again (kept per page, not in the address)
  const [filter, setFilter] = useKept<Filter>('runs:filter', NO_FILTER)
  const [ticked, setTicked] = useKept<Set<string>>('runs:ticked', EMPTY_TICKS)
  const [collapsed, setCollapsed] = useKept<Partial<Record<GroupId, boolean>>>('runs:collapsed', {})
  const [dialog, setDialog] = useState<'rename' | 'remove' | 'clear' | 'again' | null>(null)
  /** The runs the Queue again dialog is for (one from a row's menu, or the ticked ones). */
  const [againIds, setAgainIds] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const [dragging, setDragging] = useState<string | null>(null)
  /** The waiting run whose Remove was pressed (asked first). */
  const [unqueue, setUnqueue] = useState<string | null>(null)
  const inFlight = useRef(false)
  const fleet = useFleetTopic()
  const fq = useFleetQueue(true)
  /** A past or running run on a vast.ai instance and what its menu was asked to do (the dialog or call that follows). */
  const [fleetDlg, setFleetDlg] = useState<{ what: 'download' | 'forget' | 'remove'; key: string; name: string } | null>(null)

  const all = useMemo(() => (data ? buildItems(data.runs, data.queue, snap.state?.run ?? null, fleet) : []), [data, snap.state?.run, fleet])
  const shown = useMemo(() => applyFilter(all, filter), [all, filter])
  const counts = useMemo(() => chipCounts(all), [all])
  const groups = useMemo(() => groupItems(shown), [shown])
  const canTick = tickable(shown)
  const validTicked = [...ticked].filter((id) => all.some((it) => it.id === id && it.row))
  const allTicked = canTick.length > 0 && canTick.every((it) => ticked.has(it.id))

  const flip = (id: string) => setTicked((t) => {
    const n = new Set(t)
    if (n.has(id)) n.delete(id)
    else n.add(id)
    return n
  })
  const flipAll = () => setTicked((t) => {
    const n = new Set(t)
    canTick.forEach((it) => (allTicked ? n.delete(it.id) : n.add(it.id)))
    return n
  })
  const toggleGroup = (g: GroupId) => setCollapsed((c) => ({ ...c, [g]: !c[g] }))
  const n = validTicked.length
  // Compare takes 2 to 12 runs; a race stands for its configurations, so one ticked race alone is enough
  const raceTicked = all.some((it) => validTicked.includes(it.id) && it.row?.race)
  const raceAlone = n === 1 && raceTicked
  const away = all.filter((it) => validTicked.includes(it.id) && it.row?.kind === 'fleet')
  const fleetTicked = away.length
  const onlySalad = away.every((it) => it.place === 'salad')
  const awayWhere = !away.some((it) => it.place === 'salad') ? 'vast.ai (download one to compare it)' : !onlySalad ? 'SaladCloud and vast.ai' : `SaladCloud (${fleetTicked === 1 ? 'it is saved here when it has ended' : 'they are saved here when they have ended'})`
  const compareOff = fleetTicked ? `Compare reads runs saved on this PC: untick the ${fleetTicked === 1 ? 'run' : `${fleetTicked} runs`} on ${awayWhere}` : raceAlone ? '' : n < 2 ? 'Tick two or more runs to compare them' : n > MAX_RUNS ? `Compare takes at most ${MAX_RUNS} runs: untick ${n - MAX_RUNS}` : ''
  const compareLabel = raceAlone ? 'Compare configurations' : 'Compare'
  const compare = () => { if (!compareOff) navigate(compareHref(validTicked)) }
  // Fleet split parts: asked of the server only when a row's menu is opened (404: the run is not a split part, no button)
  const [parts, setParts] = useState<Record<string, RaceParts | null>>({})
  // asked again when the menu is opened after 15 seconds: a part downloaded meanwhile counts
  const partsAsked = useRef(new Map<string, number>())
  const loadParts = (id: string) => {
    const at = partsAsked.current.get(id)
    if (at != null && Date.now() - at < PARTS_FRESH_MS) return
    partsAsked.current.set(id, Date.now())
    getJson<RaceParts>(`/api/v1/compare/race-parts?run=${encodeURIComponent(id)}`).then(
      (d) => setParts((p) => ({ ...p, [id]: d })),
      (e: unknown) => {
        if (e instanceof ApiError && e.status === 404) setParts((p) => ({ ...p, [id]: null }))
        else partsAsked.current.delete(id)
      }
    )
  }
  const queue = data?.queue
  const ops: QueueOps = {
    count: queue?.waiting.length ?? 0,
    busy,
    dragging,
    setDragging,
    parts,
    loadParts,
    move: (entry, to) => queueCall(() => sendJson('POST', `/api/v1/queue/${encodeURIComponent(entry)}/move`, { to })),
    remove: setUnqueue
  }
  function queueCall(fn: () => Promise<unknown>): void {
    if (inFlight.current) return
    inFlight.current = true
    setBusy(true)
    fn().then(() => reload(), (e: unknown) => toast(e instanceof Error ? e.message : 'The request failed', 'error')).finally(() => {
      inFlight.current = false
      setBusy(false)
    })
  }
  const stopped = queueStopped(queue ?? null)
  const togglePause = () => queueCall(() => sendJson('POST', '/api/v1/queue/pause', { paused: !queue?.paused }).then(() => toast(queue?.paused ? 'The queue is running again.' : 'The queue is paused. The running one goes on; the next waits.')))
  const tickedItems = all.filter((it) => validTicked.includes(it.id))
  const canRename = n === 1 && tickedItems[0]?.row?.kind === 'history'
  const canRemove = tickedItems.some((it) => it.row && !staysRunning(it))  // (a running one stays: the dialog says so)
  const afterRemove = () => { setTicked(new Set()); reload() }
  const againTicked = tickedItems.filter((it) => it.row?.actions?.queue_again).map((it) => it.id)
  const queueAgainFor = (ids: string[]) => { setAgainIds(ids); setDialog('again') }
  const againVast = all.some((it) => againIds.includes(it.id) && /vast/i.test(it.row?.where.place ?? ''))
  // Import old runs: a background job on the server (it survives a reload of this page; found again on the next visit)
  const local = useLocalViewer().local
  const [importing, setImporting] = useState(false)
  const alive = useRef(true)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  const settleImport = (job: ImportJob | null) => {
    if (!alive.current) return
    setImporting(false)
    if (!job) return void toast('The import is still going. Look at the list again in a minute.', 'info')
    toast(job.message, job.state === 'failed' ? 'error' : 'info')
    if (job.state === 'done') reload()
  }
  useEffect(() => {
    let dead = false
    importCalls.jobs().then((r) => {
      const going = r.jobs.find((j) => j.state === 'running')
      if (dead || !going) return
      setImporting(true)
      followImport(going).then(settleImport, () => settleImport(null))
    }, () => undefined)
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const importOld = async () => {
    if (importing) return
    setImporting(true)
    try {
      const { job } = await importCalls.start()
      if (job.state === 'busy') {
        setImporting(false)
        return void toast(job.message, 'info')
      }
      settleImport(await followImport(job))
    } catch (e) {
      setImporting(false)
      toast(e instanceof Error ? e.message : 'The request failed', 'error')
    }
  }
  const names = Object.fromEntries(all.map((it) => [it.id, it.name]))
  /** One start key per press, kept over retries after a lost answer (a KeyHolder drops it once the server answered). */
  const holders = useRef(new Map<string, KeyHolder>())
  const holderFor = (k: string): KeyHolder => {
    let h = holders.current.get(k)
    if (!h) holders.current.set(k, (h = new KeyHolder()))
    return h
  }
  const onFleet = (what: FleetAct, it: Item) => {
    const key = fleetKey(it.id)
    if (what !== 'report') return setFleetDlg({ what, key, name: it.name })
    toast('Making the report. This can take a minute.')
    fleetCalls.report(holderFor(`report:${key}`), key).then(
      (r) => watchReport(r.job),
      (e: unknown) => toast(e instanceof Error ? e.message : 'The request failed', 'error')
    )
  }

  return (
    <div className="rn rn--list">
      <div className="rn-bar">
        <h1 className="rn-h1">Runs</h1>
        <div className="rn-chips" role="group" aria-label="Filter by state">
          {CHIPS.map((c) => (
            <button key={c.id} type="button" className="rz-chip" aria-pressed={filter.chip === c.id} onClick={() => setFilter({ ...filter, chip: c.id })}>
              {c.label}{data && <span className="rz-chip__count">{counts[c.id]}</span>}
            </button>
          ))}
        </div>
        <select className="rz-select rn-place" aria-label="Place" value={filter.place} onChange={(e) => setFilter({ ...filter, place: e.target.value as Filter['place'] })}>
          <option value="all">All places</option>
          <option value="pc">This PC</option>
          <option value="vast">vast.ai</option>
          {(filter.place === 'salad' || all.some((it) => it.place === 'salad')) && <option value="salad">SaladCloud</option>}
        </select>
        <label className="rz-search rn-search">
          <I.Search className="rz-icon" aria-hidden />
          <input type="search" placeholder="Search runs" aria-label="Search runs" value={filter.q} onChange={(e) => setFilter({ ...filter, q: e.target.value })} />
        </label>
        <span className="grow rn-desktop-only" />
        <span className="rn-sel rn-desktop-only">{n ? `${n} ticked` : 'Tick runs to compare, rename or remove them'}</span>
        <button type="button" className="rz-btn rz-btn--secondary rn-desktop-only" disabled={!canRename} title={canRename ? 'Name the ticked run' : 'Tick one saved run to name it'} onClick={() => setDialog('rename')}><I.Pencil className="rz-icon" aria-hidden />Rename</button>
        <button type="button" className="rz-btn rz-btn--secondary rn-desktop-only" disabled={againTicked.length === 0} title={againTicked.length ? 'Queue the ticked runs again, on this PC or on the Fleet' : 'Tick runs that can be queued again'} onClick={() => queueAgainFor(againTicked)}><I.ListPlus className="rz-icon" aria-hidden />Queue again</button>
        <button type="button" className="rz-btn rz-btn--secondary rn-desktop-only" disabled={!canRemove} title={canRemove ? 'Remove the ticked runs from the list (their files stay)' : 'Tick runs that are not running to remove them from the list'} onClick={() => setDialog('remove')}><I.Trash className="rz-icon" aria-hidden />Remove</button>
        <button type="button" className="rz-btn rz-btn--secondary rn-import" disabled={!local} aria-disabled={importing || undefined} title={!local ? LOCAL_ONLY_TEXT : importing ? 'Importing the earlier runs' : 'Bring in runs from before the history existed, and the Fleet\'s vast.ai runs'} onClick={importOld}><I.Archive className="rz-icon" aria-hidden />{importing ? 'Importing' : 'Import old runs'}</button>
        {COMPARE_READY && (
          <button type="button" className="rz-btn rz-btn--primary rn-desktop-only" disabled={!!compareOff} title={compareOff || 'Compare the ticked runs'} onClick={compare}>
            <I.GitCompare className="rz-icon" aria-hidden />{compareLabel}
          </button>
        )}
        {COMPARE_READY && n >= 2 && compareOff && <span className="rn-sel rn-desktop-only" role="note">{compareOff}</span>}
      </div>
      {error && (
        <div className="rz-lost rn-err" role="alert">
          <span>Could not read the runs: {error}</span>
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={reload}>Try again</button>
        </div>
      )}
      <div className="rn-scroll">
        <SendStrip />
        {queue?.problem && <div className="rn-stopped" role="alert"><I.Warn className="rz-icon" aria-hidden /><p>{queue.problem}</p></div>}
        {!loaded && <div className="rn-empty">Loading the runs.</div>}
        {loaded && data && all.length === 0 && <div className="rn-empty">No runs yet. A run appears here as soon as it starts.</div>}
        {loaded && data && all.length > 0 && groups.length === 0 && (
          <div className="rn-empty">No runs match. <button type="button" className="rz-link rn-linkbtn" onClick={() => setFilter(NO_FILTER)}>Clear the filters</button> to see all {all.length}.</div>
        )}
        {groups.length > 0 && !phone && (
          <table className="rn-table">
            <thead>
              <tr>
                <th><CheckBox checked={allTicked} onChange={flipAll} label="Tick all shown runs" /></th>
                <th>Name</th><th>State</th><th>Progress</th><th>Best likeness</th><th><span className="rz-sr">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              {groups.map((g) => (
                <GroupRows key={g.id} id={g.id} title={g.title} count={g.items.length} collapsed={!!collapsed[g.id]} onToggle={() => toggleGroup(g.id)} cols={6} queue={g.id === 'queued' ? { paused: !!queue?.paused, hold: queue?.hold ?? '', stopped, busy, onPause: togglePause, onClear: () => setDialog('clear') } : undefined}>
                  {g.items.map((it) => <Row key={it.id} item={it} ticked={ticked.has(it.id)} onTick={() => flip(it.id)} ops={ops} onQueueAgain={(id) => queueAgainFor([id])} onFleet={onFleet} />)}
                </GroupRows>
              ))}
            </tbody>
          </table>
        )}
        {groups.length > 0 && phone && (
          <div className="rn-cards">
            {groups.map((g) => (
              <section key={g.id} className="rn-cgrp" data-collapsed={!!collapsed[g.id]}>
                <h2 className="rn-cgrp__h">
                  <button type="button" className="rn-grpbtn" aria-expanded={!collapsed[g.id]} onClick={() => toggleGroup(g.id)}>
                    <I.ChevronDown className="rz-icon" aria-hidden /><span>{g.title}</span><span className="rn-grp__n">{g.items.length}</span>
                  </button>
                </h2>
                {g.id === 'queued' && (
                  <div className="rn-qbar">
                    <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} onClick={togglePause}>{queue?.paused ? <I.Play className="rz-icon" aria-hidden /> : <I.Pause className="rz-icon" aria-hidden />}{queue?.paused ? 'Resume the queue' : 'Pause the queue'}</button>
                    <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={() => setDialog('clear')}><I.Trash className="rz-icon" aria-hidden />Clear</button>
                  </div>
                )}
                {g.id === 'queued' && stopped && <QueueStopped {...stopped} />}
                {!collapsed[g.id] && <div className="rn-cgrid">{g.items.map((it) => <Card key={it.id} item={it} ticked={ticked.has(it.id)} onTick={() => flip(it.id)} ops={ops} onQueueAgain={(id) => queueAgainFor([id])} onFleet={onFleet} />)}</div>}
              </section>
            ))}
          </div>
        )}
        <FleetQueue state={fq} reload={fq.reload} apply={fq.apply} />
      </div>
      {phone && n >= 1 && (
        <div className="rn-compare-bar">
          <span><b>{n}</b> {n === 1 ? 'run' : 'runs'} ticked</span>
          {againTicked.length > 0 && <button type="button" className="rz-iconbtn" aria-label="Queue again" title="Queue again" onClick={() => queueAgainFor(againTicked)}><I.ListPlus className="rz-icon" aria-hidden /></button>}
          {canRename && <button type="button" className="rz-iconbtn" aria-label="Rename" title="Rename" onClick={() => setDialog('rename')}><I.Pencil className="rz-icon" aria-hidden /></button>}
          {canRemove && <button type="button" className="rz-iconbtn" aria-label="Remove from the list" title="Remove from the list" onClick={() => setDialog('remove')}><I.Trash className="rz-icon" aria-hidden /></button>}
          {COMPARE_READY && (n >= 2 || raceAlone) && <button type="button" className="rz-btn rz-btn--primary" disabled={!!compareOff} title={compareOff || undefined} onClick={compare}><I.GitCompare className="rz-icon" aria-hidden />{compareLabel}</button>}
          {COMPARE_READY && n >= 2 && compareOff && <small className="rz-faint" role="note">{compareOff}</small>}
        </div>
      )}
      {dialog === 'rename' && tickedItems[0]?.row && <RenameDialog id={tickedItems[0].id} current={tickedItems[0].row.label} onClose={() => setDialog(null)} onDone={afterRemove} />}
      {dialog === 'remove' && <RemoveDialog items={tickedItems.map(removeItem)} hasVast={tickedItems.some((it) => it.row?.kind !== 'fleet' && /vast/i.test(it.row?.where.place ?? ''))} onClose={() => setDialog(null)} onDone={afterRemove} />}
      {dialog === 'again' && <QueueAgainDialog ids={againIds} names={names} vast={againVast} onClose={() => setDialog(null)} onDone={reload} />}
      {unqueue && <RemoveWaitingDialog name={all.find((it) => it.queue?.entry === unqueue)?.name ?? 'this run'} onClose={() => setUnqueue(null)} onRemove={() => queueCall(() => sendJson('DELETE', `/api/v1/queue/${encodeURIComponent(unqueue)}`).then(() => toast('Removed from the queue.')))} />}
      {dialog === 'clear' && <ClearQueueDialog onClose={() => setDialog(null)} onDone={reload} />}
      {fleetDlg?.what === 'download' && (
        <DownloadKindsDialog
          title={`Download ${fleetDlg.name}`}
          onClose={() => setFleetDlg(null)}
          send={async (kinds, to) => {
            await fleetCalls.download(holderFor(`download:${fleetDlg.key}:${to}:${kinds.join(',')}`), fleetDlg.key, kinds, to)
            return to === 'drive' ? 'The upload to Google Drive started. Open the run to see its progress.' : 'The download started. Open the run to see its progress.'
          }}
        />
      )}
      {fleetDlg?.what === 'forget' && <ForgetRunDialog keyName={fleetDlg.key} name={fleetDlg.name} onClose={() => setFleetDlg(null)} onDone={reload} />}
      {fleetDlg?.what === 'remove' && <RemoveFleetRunsDialog runKeys={[fleetDlg.key]} onClose={() => setFleetDlg(null)} onDone={reload} />}
    </div>
  )
}

/** The waiting run that could not start, why, and what to do: pressing Resume alone tries the same settings again. */
function QueueStopped({ name, why }: { name: string; why: string }) {
  return (
    <div className="rn-stopped" role="status">
      <I.Warn className="rz-icon" aria-hidden />
      <p><b>The queue is paused. {name} could not start.</b> {why} <span className="rz-muted">Resume tries the same settings again. To change them, remove this run and queue it again.</span></p>
    </div>
  )
}

function GroupRows(props: { id: GroupId; title: string; count: number; collapsed: boolean; onToggle: () => void; cols: number; queue?: { paused: boolean; hold: string; stopped: ReturnType<typeof queueStopped>; busy: boolean; onPause: () => void; onClear: () => void }; children: React.ReactNode }) {
  return (
    <>
      <tr className="rn-grp" data-grp={props.id} data-collapsed={props.collapsed}>
        <td colSpan={props.cols}>
          <button type="button" className="rn-grpbtn rn-grp__in" aria-expanded={!props.collapsed} onClick={props.onToggle}>
            <I.ChevronDown className="rz-icon" aria-hidden /><span>{props.title}</span><span className="rn-grp__n">{props.count}</span>
          </button>
          {props.queue && (
            <span className="rn-grp__ops">
              {props.queue.paused && <span className="rz-badge rz-badge--sm rz-badge--warn"><I.Pause className="rz-icon" aria-hidden />Paused</span>}
              {props.queue.hold && <span className="rz-badge rz-badge--sm" title={props.queue.hold}><I.Clock className="rz-icon" aria-hidden />Waits for a LoRA test</span>}
              <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={props.queue.busy} onClick={props.queue.onPause}>{props.queue.paused ? <I.Play className="rz-icon" aria-hidden /> : <I.Pause className="rz-icon" aria-hidden />}{props.queue.paused ? 'Resume the queue' : 'Pause the queue'}</button>
              <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={props.queue.busy} onClick={props.queue.onClear}><I.Trash className="rz-icon" aria-hidden />Clear</button>
            </span>
          )}
        </td>
      </tr>
      {props.queue?.stopped && <tr className="rn-qstop"><td colSpan={props.cols}><QueueStopped {...props.queue.stopped} /></td></tr>}
      {!props.collapsed && props.children}
    </>
  )
}
