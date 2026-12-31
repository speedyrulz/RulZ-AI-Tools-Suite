// Your vast.ai instances: one compact card each, with its menu (stop, start, reboot, update the Trainer, favorite or
// ignore its machine, remove from the Fleet, render on this PC, destroy). Actions only a browser on this PC may take are
// greyed with the reason elsewhere; the server's 403 is handled too.
import { useEffect, useMemo, useState } from 'react'
import * as I from './icons'
import { AppLink } from './components'
import { PopMenu } from './ui'
import type { MenuItem } from './ui'
import { RUNS_HREF, runHref } from './route'
import { toast } from './toast'
import { etaText, wholePercent } from './format'
import {
  applyOverrides, chainedPoll, errorText, instanceMenu, leftover, markText, newerText, openInstanceWebui, overlayFleet, perHour, queueStopText, releasedRemoved, removeLabel, runIdFor, runLine, sendLine, settledPending, STARTING_POLL_MS, stateLook, trainerText, webuiGate
} from './gpusModel'
import type { FleetTopic, MenuId, RenderAnswer, VastInstance, WebuiLink } from './gpusModel'
import { sendJson } from './api'
import type { Send } from './sendModel'
import { useSends } from './useSends'
import { SendStripView } from './SendProgress'
import { DestroyDialog, MarkDialog, RebootDialog, RemoveFleetDialog, RenderDialog, StartDialog, StopDialog, UpdateDialog } from './GpusDialogs'
import type { DialogProps } from './GpusDialogs'
import { forgetOverrides, freshInstances, getOverrides, setRender, unmark, useInstances, useOverrides, useRender } from './useGpus'
import { useFleetTopic } from './useRuns'

const MENU_ICON: Record<MenuId, keyof typeof I> = {
  stop: 'Stop', start: 'Play', reboot: 'RotateCcw', update: 'Download', render: 'Cpu', favorite: 'Sparkles', ignore: 'EyeOff', fleet_remove: 'ListX', destroy: 'Trash'
}

type Open = { id: MenuId; inst: VastInstance } | null

export function InstanceCard(props: { inst: VastInstance; topic: FleetTopic | null; local: boolean; render: RenderAnswer | null; /** The send going to this instance, from the sends list (its steps). */ send?: Send | null; onPick: (id: MenuId, inst: VastInstance) => void }) {
  const { inst, topic, local } = props
  const look = stateLook(inst)
  const run = runLine(inst, topic)
  const sending = sendLine(inst.send, props.send)
  const runId = runIdFor(topic, inst.id)
  const rv = props.render?.instances[String(inst.id)] ?? null
  const items: MenuItem[] = instanceMenu(inst, local, rv).map((m) => ({
    label: m.label, icon: MENU_ICON[m.id], danger: m.danger, disabled: m.disabled, note: m.note, sep: m.sep, onClick: () => props.onPick(m.id, inst)
  }))
  const newer = newerText(inst)
  const mark = markText(inst.mark)
  const fl = inst.fleet
  const web = webuiGate(inst, local)
  const [opening, setOpening] = useState(false)
  const openWebui = () => {
    setOpening(true)
    openInstanceWebui(inst.id, (id) => sendJson<WebuiLink>('POST', `/api/v1/fleet/instances/${id}/webui`), (u, t, f) => window.open(u, t, f)).then((r) => {
      if (!r.ok) toast(r.text, 'error')
      else for (const n of r.notes) toast(n)
    }).finally(() => setOpening(false))
  }
  return (
    <article className={`gp-card gp-card--${look.tone}`} aria-label={`Instance ${inst.id}`} data-testid={`inst-${inst.id}`}>
      <header className="gp-card__h">
        <div className="gp-card__t">
          <b>{inst.num_gpus && inst.num_gpus > 1 ? `${inst.num_gpus} x ` : ''}{inst.gpu_name || 'Instance'}</b>
          <span className="rz-faint gp-small">#{inst.id}{inst.label ? ` · ${inst.label}` : ''}</span>
        </div>
        <span className={`rz-badge${look.tone === 'ok' ? ' rz-badge--ok' : look.tone === 'warn' ? ' rz-badge--warn' : look.tone === 'danger' ? ' rz-badge--danger' : look.tone === 'accent' ? ' rz-badge--accent' : ''}`}>{look.label}</span>
        <PopMenu label={`Actions for instance ${inst.id}`} icon="More" small items={items} />
      </header>
      <dl className="gp-facts">
        <div><dt>Price</dt><dd>{perHour(inst.per_hour ?? inst.dph_total)}{inst.stopped && inst.storage_per_hour ? <small> disk only: {perHour(inst.storage_per_hour)}</small> : null}</dd></div>
        <div><dt>Trainer</dt><dd>{trainerText(inst).replace(/^Trainer /, '')}{newer && <small className="gp-warnword"> {newer}</small>}</dd></div>
        {fl && fl.disk_free_gb != null && <div><dt>Disk</dt><dd>{Math.round(fl.disk_free_gb)} GB free{fl.disk_total_gb ? <small> of {Math.round(fl.disk_total_gb)}</small> : null}</dd></div>}
      </dl>
      {run && (
        <div className="gp-run">
          <I.Activity className="rz-icon" aria-hidden />
          {runId ? <AppLink href={runHref(runId)} className="gp-run__link" title="Open this run">{run.job}</AppLink> : <AppLink href={RUNS_HREF} className="gp-run__link" title="Open the runs">{run.job}</AppLink>}
          <span className="rz-muted gp-small">{[run.progress, run.eta ? `${etaText(run.eta)} left` : ''].filter(Boolean).join(' · ')}</span>
          {run.frac != null && <span className="rz-progress gp-run__bar" role="progressbar" aria-label="Progress" aria-valuenow={wholePercent(run.frac)}><span className="rz-progress__fill" style={{ width: `${wholePercent(run.frac)}%` }} /></span>}
        </div>
      )}
      {sending && (
        <div className={`gp-send gp-send--${sending.tone}`} role="status" data-testid={`inst-send-${inst.id}`}>
          <I.Send className="rz-icon" aria-hidden />
          <div className="gp-send__t">
            <b>{sending.tone === 'failed' ? sending.headline : `Sending ${sending.job || 'a run'} here`}</b>
            {sending.tone !== 'failed' && <span>{sending.headline}</span>}
            {sending.text && <span className="rz-muted gp-small">{sending.text}</span>}
            {sending.tone === 'going' && (
              <span className="rz-progress gp-send__bar" role="progressbar" aria-label="Progress of this step" aria-valuenow={sending.frac != null ? Math.round(sending.frac * 100) : undefined} aria-valuemin={0} aria-valuemax={100}>
                {sending.frac == null ? <span className="rz-progress__fill rz-progress__fill--busy" /> : <span className="rz-progress__fill" style={{ width: `${Math.max(2, Math.round(sending.frac * 100))}%` }} />}
              </span>
            )}
            <span className="rz-faint gp-small">The run starts by itself when the send is through. Every step is listed above.</span>
          </div>
        </div>
      )}
      {fl?.queue_stopped && !inst.stopped && <p className="gp-small gp-bad" role="status" data-testid={`inst-stopped-${inst.id}`}>{queueStopText(fl.queue_stopped)}</p>}
      {!run && !sending && inst.in_fleet && fl && !inst.stopped && <p className="rz-faint gp-small">No run going.</p>}
      {leftover(inst) && (
        <div className="gp-left" data-testid={`inst-left-${inst.id}`}>
          <span className="rz-muted gp-small">It is not on your vast.ai account any more (destroyed, or the rental ended). It is listed because the Fleet still remembers it. Its runs stay on the Runs page.</span>
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => props.onPick('fleet_remove', inst)}><I.ListX className="rz-icon" aria-hidden />{removeLabel(inst)}</button>
        </div>
      )}
      <div className="gp-tags">
        {mark && <span className="rz-badge rz-badge--sm">{inst.mark === 'favorite' ? <I.Sparkles className="rz-icon" aria-hidden /> : <I.EyeOff className="rz-icon" aria-hidden />}{mark}</span>}
        {inst.in_fleet && fl && !fl.accept && <span className="rz-badge rz-badge--sm" title="The Fleet queue does not send runs here">Queue off</span>}
        {rv?.running && <span className="rz-badge rz-badge--sm rz-badge--accent" title={rv.text}><I.Cpu className="rz-icon" aria-hidden />Rendering on this PC</span>}
        {inst.send && <span className="rz-badge rz-badge--sm" title={inst.send.job}>Send {inst.send.state}</span>}
        {!inst.ours && inst.on_account && <span className="rz-badge rz-badge--sm" title="This app did not rent this instance">Rented elsewhere</span>}
      </div>
      {web.show && (
        <div className="gp-tags">
          <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" data-webui={inst.id} disabled={web.disabled || opening} title={web.reason || "Opens the instance's own WebUI in a new tab"} onClick={openWebui}>
            <I.ExternalLink className="rz-icon" aria-hidden />Open the instance's WebUI
          </button>
          {web.disabled && <span className="rz-faint gp-small">{web.reason}</span>}
        </div>
      )}
      {inst.update_job && inst.update_job.state !== 'done' && <p className={`gp-small ${inst.update_job.state === 'failed' ? 'gp-bad' : 'rz-muted'}`} role="status">{inst.update_job.message}</p>}
      {fl?.error && <p className="gp-small gp-bad" title={fl.error}>{fl.error}</p>}
    </article>
  )
}

/** The send that goes to this instance: the one its own note names, else the one the sends list says is for it. */
export function sendFor(i: VastInstance, sends: Send[] | undefined): Send | null {
  if (!sends) return null
  return (i.send ? sends.find((s) => s.id === i.send?.id) : undefined) ?? sends.find((s) => s.instance === i.id) ?? null
}

/** The instance cards. `local` is whether this browser is on the PC (the instances answer says it). */
export function InstancesPanel({ onLocal }: { onLocal?: (local: boolean) => void }) {
  const inst = useInstances(true)
  const topic = useFleetTopic<FleetTopic>(true)
  const render = useRender(!!inst.data?.instances.some((i) => i.in_fleet))
  // the sends that are going: the strip above the cards lists their steps, and each card names the step of its own
  const sends = useSends(true, true)
  const [open, setOpen] = useState<Open>(null)
  const ov = useOverrides()
  const listed = inst.data?.instances
  // a clock for the destroyed ids' hiding time: it only ticks while one is remembered
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!ov.removed.length) return
    setNow(Date.now())
    const t = setInterval(() => setNow(Date.now()), 5000)
    return () => clearInterval(t)
  }, [ov.removed.length])
  const list = useMemo(() => applyOverrides(overlayFleet(listed ?? [], topic), ov.pending, ov.removed, ov.removedSince, now), [listed, topic, ov, now])
  const local = inst.data?.local ?? false
  useEffect(() => { if (inst.data) onLocal?.(inst.data.local) }, [inst.data, onLocal])
  // an update is going: ask more often so the card follows it
  const updating = list.some((i) => i.update_job?.state === 'going' || i.fleet?.updating)
  const reload = inst.reload
  useEffect(() => {
    if (!updating) return
    const t = setInterval(reload, 5000)
    return () => clearInterval(t)
  }, [updating, reload])

  // a rented instance not listed yet: ask again every 3 s until it is, for up to a minute; a destroyed one leaves the removed list once vast.ai stops naming it
  const pendingIds = Object.keys(ov.pending)
  useEffect(() => {
    if (!listed) return
    const ids = listed.map((i) => i.id)
    forgetOverrides(settledPending(ids, ov.since, Date.now()), releasedRemoved(ov.removed, ov.removedSince, ids, now))
  }, [listed, ov.since, ov.removed, ov.removedSince, now])
  // one request at a time: ask (with a real account read) again 3 s after the last answer, not on a fixed clock
  const waiting = pendingIds.length > 0
  const setAnswer = inst.setData
  useEffect(() => {
    if (!waiting) return
    return chainedPoll(async () => {
      const answer = await freshInstances()
      setAnswer(answer)
      const o = getOverrides()
      forgetOverrides(settledPending(answer.instances.map((i) => i.id), o.since, Date.now()), [])
      return Object.keys(getOverrides().pending).length === 0
    }, STARTING_POLL_MS)
  }, [waiting, setAnswer])

  const done = () => { inst.reload(); render.reload() }
  const pick = (id: MenuId, i: VastInstance) => {
    if (id === 'favorite' && i.mark === 'favorite' && i.machine_id) {
      unmark(i.machine_id, 'favorite').then(() => { toast(`Machine ${i.machine_id} is no longer a favorite.`); done() }, (e: unknown) => toast(errorText(e), 'error'))
      return
    }
    if (id === 'ignore' && i.mark === 'ignored' && i.machine_id) {
      unmark(i.machine_id, 'ignore').then(() => { toast(`Machine ${i.machine_id} is not ignored any more.`); done() }, (e: unknown) => toast(errorText(e), 'error'))
      return
    }
    if (id === 'render' && render.data?.instances[String(i.id)]?.running) {
      setRender(i.id, { on: false }).then(() => { toast(`Rendering for instance ${i.id} is off.`); done() }, (e: unknown) => toast(errorText(e), 'error'))
      return
    }
    setOpen({ id, inst: i })
  }
  const close = () => setOpen(null)

  if (!inst.loaded) return <p className="gp-note" role="status">Reading your instances.</p>
  if (inst.missing) return <p className="rz-lede">Your vast.ai instances are managed from the PC that rents them: this server has none.</p>
  if (inst.error && !inst.data) return <div className="gp-note"><I.Warn className="rz-icon" aria-hidden />{`Your instances could not be read: ${inst.error}`} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={inst.reload}>Try again</button></div>
  const a = inst.data
  if (a && !a.available) return <p className="gp-note"><I.Info className="rz-icon" aria-hidden />{a.why || 'vast.ai is not set up on this PC.'}</p>
  const dp: DialogProps = { inst: open?.inst as VastInstance, onClose: close, onDone: done }
  return (
    <div className="gp-instances">
      {/* a send that is going: its steps, as on Runs (a send that rents has no card below until the instance exists) */}
      <SendStripView s={sends} local={local} />
      {a?.error && <p className="gp-note"><I.Warn className="rz-icon" aria-hidden />{`vast.ai could not be read lately: ${a.error}`}</p>}
      {a?.fleet_error && <p className="gp-note"><I.Warn className="rz-icon" aria-hidden />{a.fleet_error}</p>}
      {a?.machines_error && <p className="gp-note"><I.Warn className="rz-icon" aria-hidden />{a.machines_error}</p>}
      {list.length === 0 && <div className="rp-empty">You have no vast.ai instances. Rent one under Rent.</div>}
      <div className="gp-grid">
        {list.map((i) => <InstanceCard key={i.id} inst={i} topic={topic} local={local} render={render.data} send={sendFor(i, sends.data?.sends)} onPick={pick} />)}
      </div>
      {open?.id === 'stop' && <StopDialog {...dp} />}
      {open?.id === 'start' && <StartDialog {...dp} />}
      {open?.id === 'reboot' && <RebootDialog {...dp} />}
      {open?.id === 'update' && <UpdateDialog {...dp} />}
      {open?.id === 'destroy' && <DestroyDialog {...dp} />}
      {open?.id === 'fleet_remove' && <RemoveFleetDialog {...dp} />}
      {(open?.id === 'favorite' || open?.id === 'ignore') && <MarkDialog {...dp} kind={open.id} />}
      {open?.id === 'render' && <RenderDialog {...dp} view={render.data?.instances[String(open.inst.id)] ?? null} gpus={render.data?.gpus ?? []} quants={render.data?.quants ?? []} />}
    </div>
  )
}
