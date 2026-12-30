// Spend (credit, today / 7 / 30 days, per instance and per run, budget and low-credit alerts: alerts, not a cap) and
// Automation (automatic downloads per kind and interval, watches, recent events).
import { useEffect, useMemo, useState } from 'react'
import * as I from './icons'
import { AppLink } from './components'
import { runHref } from './route'
import { toast } from './toast'
import { whenText } from './format'
import {
  downloadRows, errorText, eventText, goingLine, hoursText, modesFor, parseBound, parseMoneyInput, perHour, pressNote, saveTo, spendNotes, usd, watchText,
  STATES_DRIVE_ONLY, STAYS_REASON
} from './gpusModel'
import type { AccountAnswer, Alert, DownloadsAnswer, SpendAnswer } from './gpusModel'
import { DriveBlock, useDrive } from './DriveBlock'
import {
  addWatch, dismissAlert, putDownloads, readSpend, refreshAccount, removeWatch, saveSpendSettings, useCreditTopic, useDownloads, useEvents, useSpend, useWatches
} from './useGpus'

function Missing({ what }: { what: string }) {
  return <p className="gp-note"><I.Info className="rz-icon" aria-hidden /><span>{what} is not available here.</span></p>
}

// ---------------------------------------------------------------- spend

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return <div className="rp-num"><dt>{label}</dt><dd>{value}{sub ? <small> {sub}</small> : null}</dd></div>
}

export function SpendPanel({ acct, onAcct }: { acct: AccountAnswer | null; onAcct: () => void }) {
  const spend = useSpend(true)
  const credit = useCreditTopic(true)
  const d = spend.data
  const [budget, setBudget] = useState('')
  const [low, setLow] = useState('')
  const [busy, setBusy] = useState(false)
  // drawn from the saved settings, and again only when those change: reading the spending again leaves what is typed
  const savedBudget = d?.settings.daily_budget
  const savedLow = d?.settings.low_hours
  useEffect(() => setBudget(savedBudget ? String(savedBudget) : ''), [savedBudget])
  useEffect(() => setLow(savedLow ? String(savedLow) : ''), [savedLow])
  const live = credit?.available ? credit : null
  const dollars = live?.dollars ?? acct?.credit ?? null
  const hours = live?.hours_left ?? acct?.hours_left ?? null
  const perH = live?.per_hour ?? acct?.burn?.per_hour ?? null
  const notes = spendNotes({ credit: dollars, hours_left: hours, burn: acct?.burn }, d)
  const alerts: Alert[] = (live?.alerts ?? acct?.alerts ?? []).filter((a) => a.id != null)

  const save = async () => {
    const b = parseMoneyInput(budget || '0')
    const l = parseMoneyInput(low || '0')
    if (b == null || l == null) {
      toast('Both are numbers, 0 or more (empty or 0: no alert).', 'error')
      return
    }
    setBusy(true)
    try {
      const r = await saveSpendSettings({ daily_budget: b, low_hours: l })
      toast('Saved. ' + r.alerts_note)
      spend.reload()
    } catch (e) {
      toast(errorText(e), 'error')
    }
    setBusy(false)
  }
  const refresh = async () => {
    setBusy(true)
    try {
      spend.setData(await readSpend(true))
      await refreshAccount()
      onAcct()
    } catch (e) {
      toast(errorText(e), 'error')
    }
    setBusy(false)
  }
  if (spend.missing && !d) return <Missing what="Spending" />
  if (!spend.loaded) return <p className="gp-note" role="status">Reading what you spent.</p>
  return (
    <div className="gp-spend">
      <dl className="gp-stats">
        <Stat label="Credit" value={usd(dollars)} />
        <Stat label="Lasts about" value={hoursText(hours) || '-'} sub={perH != null ? `at ${perHour(perH)}` : undefined} />
        <Stat label="Billing now" value={perHour(perH)} sub={acct?.burn?.running != null ? `${acct.burn.running} running, ${acct.burn.stopped ?? 0} stopped` : undefined} />
      </dl>
      {notes.map((n) => <p key={n.id} className="gp-note gp-note--warn" role="status"><I.Warn className="rz-icon" aria-hidden /><span>{n.text}</span></p>)}
      {alerts.map((a) => (
        <p key={`${a.id}-${a.at}`} className="gp-note gp-note--warn" role="alert"><I.Warn className="rz-icon" aria-hidden /><span>{a.text}</span>
          <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => dismissAlert(a.id as number).then(onAcct, (e: unknown) => toast(errorText(e), 'error'))}>Dismiss</button></p>
      ))}
      {spend.error && !d && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{spend.error}</p>}
      {d && <SpendTables d={d} />}
      <section className="rp-card gp-sec" aria-label="Alerts">
        <div className="rp-card__h"><h2>Alerts</h2></div>
        <p className="gp-small rz-muted">{d?.alerts_note ?? 'These are alerts (a notification once), not a cap: nothing is stopped or refused.'}</p>
        <div className="gp-row">
          <label className="gp-f"><span>Daily budget ($, empty for none)</span><input className="rz-input gp-num" inputMode="decimal" value={budget} onChange={(e) => setBudget(e.target.value)} /></label>
          <label className="gp-f"><span>Warn when credit lasts under (hours)</span><input className="rz-input gp-num" inputMode="decimal" value={low} onChange={(e) => setLow(e.target.value)} /></label>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={busy || !d} onClick={save}>Save</button>
        </div>
      </section>
      <div className="gp-row">
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} onClick={refresh}><I.RotateCcw className="rz-icon" aria-hidden />Read vast.ai's charges again</button>
        {acct?.traffic_note && <span className="gp-small rz-faint">{acct.traffic_note}</span>}
      </div>
    </div>
  )
}

function SpendTables({ d }: { d: SpendAnswer }) {
  return (
    <>
      <section className="rp-card gp-sec" aria-label="Spent">
        <div className="rp-card__h"><h2>Spent</h2></div>
        <table className="gp-table">
          <thead><tr><th>Period</th><th>Estimated</th><th>Billed by vast.ai</th></tr></thead>
          <tbody>{d.periods.map((p) => <tr key={p.name}><td>{p.name}</td><td className="rz-tnum">{usd(p.estimated)}</td><td className="rz-tnum">{d.billed ? usd(p.billed) : '-'}</td></tr>)}</tbody>
        </table>
        {d.charges_error && <p className="gp-small gp-bad">{`vast.ai's charges could not be read: ${d.charges_error}`}</p>}
        {d.lines.map((l) => <p key={l} className="gp-small rz-muted">{l}</p>)}
      </section>
      {d.instances.length > 0 && (
        <section className="rp-card gp-sec" aria-label="Per instance">
          <div className="rp-card__h"><h2>Per instance, last 7 days</h2></div>
          <div className="gp-scroll">
            <table className="gp-table">
              <thead><tr><th>Instance</th><th>Estimated</th><th>Training</th><th>Idle</th><th>Stopped</th></tr></thead>
              <tbody>{d.instances.map((i) => (
                <tr key={i.id}><td>{i.gpu || 'Instance'} <span className="rz-faint">#{i.id}{i.label ? ` · ${i.label}` : ''}</span></td><td className="rz-tnum">{usd(i.estimated)}</td><td className="rz-tnum">{usd(i.training)}</td>
                  <td className="rz-tnum">{usd(i.idle)}{i.idle_hours ? <small className="rz-faint"> {hoursText(i.idle_hours)}</small> : null}</td><td className="rz-tnum">{usd(i.stopped)}</td></tr>
              ))}</tbody>
            </table>
          </div>
        </section>
      )}
      {d.runs.length > 0 && (
        <section className="rp-card gp-sec" aria-label="Per run">
          <div className="rp-card__h"><h2>Per run, last 30 days</h2></div>
          <div className="gp-scroll">
            <table className="gp-table">
              <thead><tr><th>Run</th><th>Instance</th><th>Started</th><th>Cost</th></tr></thead>
              <tbody>{d.runs.map((r) => (
                <tr key={r.key}><td><AppLink href={runHref(`fleet:${r.key}`)} className="rz-link">{r.job || r.key}</AppLink></td><td>{r.instance ?? '-'}</td><td>{whenText(r.start)}</td><td className="rz-tnum">{usd(r.cost)}</td></tr>
              ))}</tbody>
            </table>
          </div>
        </section>
      )}
    </>
  )
}

// ---------------------------------------------------------------- automation

export function Downloads({ d, onDone }: { d: DownloadsAnswer; onDone: () => void }) {
  const [every, setEvery] = useState(d.every != null ? String(d.every) : '')
  const [busy, setBusy] = useState(false)
  useEffect(() => setEvery(d.every != null ? String(d.every) : ''), [d.every])
  const rows = downloadRows(d)
  const drive = useDrive()
  const connected = drive.data?.connected ?? false
  const toDrive = () => {
    const block = document.getElementById('gp-drive')
    block?.scrollIntoView({ block: 'nearest' })
    block?.focus()
  }
  const set = async (body: { modes?: Record<string, string>; every?: number; to?: Record<string, string> }) => {
    setBusy(true)
    try {
      await putDownloads(body)
      onDone()
    } catch (e) {
      toast(errorText(e), 'error')
    }
    setBusy(false)
  }
  const saveEvery = () => {
    const n = parseBound(every)
    if (n == null || n < 30) toast('The interval is a number of seconds, 30 or more.', 'error')
    else void set({ every: Math.round(n) })
  }
  return (
    <section className="rp-card gp-sec" aria-label="Automatic downloads">
      <div className="rp-card__h"><h2>Automatic downloads</h2></div>
      <p className="gp-small rz-muted gp-wrap">What the Fleet copies from an instance, when, and where to. On this PC the files go to {d.folder || 'the Fleet downloads folder'}.</p>
      {d.drive_kinds && drive.data && !connected && (
        <p className="gp-note"><I.Info className="rz-icon" aria-hidden /><span>Google Drive cannot be picked under Save to until it is connected.</span>
          <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={toDrive}>Go to Google Drive</button></p>
      )}
      <div className="gp-kinds">
        {rows.map((r) => {
          const where = saveTo(d, r.kind, connected)
          return (
            <div key={r.kind} className="gp-kind" role="group" aria-label={r.label}>
              <p className="gp-kind__name">{r.label}</p>
              <div className="gp-kind__pair">
                <label className="gp-f"><span>When</span>
                  <select className="rz-select" aria-label={`${r.label}: when`} value={r.mode} disabled={busy} onChange={(e) => void set({ modes: { [r.kind]: e.target.value } })}>
                    {modesFor(d, r.kind).map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                  </select>
                </label>
                {d.drive_kinds && (
                  <label className="gp-f"><span>Save to</span>
                    <select className="rz-select" aria-label={`${r.label}: save to`} value={where?.value ?? 'pc'} disabled={busy || !where || where.disabled}
                      onChange={(e) => void set({ to: { [r.kind]: e.target.value } })}>
                      {where ? where.options.map((o) => <option key={o.value} value={o.value} disabled={o.disabled}>{o.label}</option>) : <option value="pc">This PC</option>}
                    </select>
                  </label>
                )}
              </div>
              {d.drive_kinds && !where && <p className="gp-small rz-muted">{STAYS_REASON}</p>}
              {r.kind === 'states' && where?.value === 'drive' && <p className="gp-note gp-note--warn"><I.Warn className="rz-icon" aria-hidden /><span>{STATES_DRIVE_ONLY}</span></p>}
            </div>
          )
        })}
      </div>
      <div className="gp-row">
        <label className="gp-f"><span>Look every (seconds, 30 or more)</span><input className="rz-input gp-num" inputMode="numeric" value={every} onChange={(e) => setEvery(e.target.value)} /></label>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={saveEvery}>Save</button>
      </div>
      {d.going.length > 0 && (
        <ul className="gp-list" aria-label="Downloads going">
          {d.going.map((g) => <li key={`${g.run}-${g.kinds.join()}`}>{goingLine(g)}</li>)}
        </ul>
      )}
      {d.drive_kinds && <DriveBlock drive={drive} kinds={d.kinds} onChanged={onDone} />}
    </section>
  )
}

function Watches() {
  const w = useWatches(true)
  const [metric, setMetric] = useState('')
  const [op, setOp] = useState<'above' | 'below'>('above')
  const [value, setValue] = useState('')
  const [job, setJob] = useState('')
  const [inst, setInst] = useState('')
  const [repeat, setRepeat] = useState(false)
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const groups = useMemo(() => (w.data ? ([['A run', w.data.metrics.run], ['Its last likeness probe', w.data.metrics.probe], ['The machine', w.data.metrics.machine]] as [string, string[]][]) : []), [w.data])
  const add = async () => {
    const n = parseBound(value)
    const i = inst.trim() ? parseBound(inst) : null
    if (!metric || n == null) { toast('Pick what to watch and give a number.', 'error'); return }
    if (inst.trim() && (i == null || i <= 0)) { toast('The instance is its number.', 'error'); return }
    setBusy(true)
    const r = await addWatch({ metric, op, value: n, ...(job.trim() ? { job: job.trim() } : {}), ...(i ? { instance: i } : {}), repeat, ...(note.trim() ? { note: note.trim() } : {}) })
    setBusy(false)
    if (r.outcome === 'done') { toast('Watch added.'); setValue(''); setNote(''); w.reload() }
    else toast(pressNote(r.outcome, r.error instanceof Error ? r.error.message : ''), 'error')
  }
  const remove = async (id: string) => {
    const r = await removeWatch(id)
    if (r.outcome === 'done') { toast('Watch removed.'); w.reload() }
    else toast(pressNote(r.outcome, r.error instanceof Error ? r.error.message : ''), 'error')
  }
  if (w.missing && !w.data) return <Missing what="The Fleet" />
  return (
    <section className="rp-card gp-sec" aria-label="Watches">
      <div className="rp-card__h"><h2>Watches</h2></div>
      <p className="gp-small rz-muted">A watch tells you (a notification) when a number crosses a value. It changes nothing on its own.</p>
      {w.data && w.data.watches.length === 0 && <p className="gp-small rz-faint">No watches yet.</p>}
      <ul className="gp-list">
        {(w.data?.watches ?? []).map((x) => (
          <li key={x.id} className="gp-intent"><span>{watchText(x)}</span>
            <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-label={`Remove the watch on ${x.metric}`} onClick={() => void remove(x.id)}><I.Trash className="rz-icon" aria-hidden />Remove</button></li>
        ))}
      </ul>
      <div className="gp-grid2">
        <label className="gp-f"><span>Watch</span>
          <select className="rz-select" value={metric} onChange={(e) => setMetric(e.target.value)}>
            <option value="">Pick a number</option>
            {groups.map(([g, ms]) => <optgroup key={g} label={g}>{ms.map((m) => <option key={m} value={m}>{m.replace(/_/g, ' ')}</option>)}</optgroup>)}
          </select></label>
        <label className="gp-f"><span>When it goes</span>
          <select className="rz-select" value={op} onChange={(e) => setOp(e.target.value as 'above' | 'below')}><option value="above">above</option><option value="below">below</option></select></label>
        <label className="gp-f"><span>This value</span><input className="rz-input" inputMode="decimal" value={value} onChange={(e) => setValue(e.target.value)} /></label>
        <label className="gp-f"><span>Job (empty: any)</span><input className="rz-input" value={job} onChange={(e) => setJob(e.target.value)} /></label>
        <label className="gp-f"><span>Instance (empty: any)</span><input className="rz-input" inputMode="numeric" value={inst} onChange={(e) => setInst(e.target.value)} /></label>
        <label className="gp-f"><span>Note</span><input className="rz-input" value={note} maxLength={200} onChange={(e) => setNote(e.target.value)} /></label>
      </div>
      <div className="gp-row">
        <label className="gp-tick"><input type="checkbox" checked={repeat} onChange={(e) => setRepeat(e.target.checked)} /><span>Tell me every time, not once</span></label>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => void add()}><I.Plus className="rz-icon" aria-hidden />Add the watch</button>
      </div>
    </section>
  )
}

function Events() {
  const ev = useEvents(true)
  if (ev.missing && !ev.data) return null
  const list = [...(ev.data?.events ?? [])].reverse()
  return (
    <section className="rp-card gp-sec" aria-label="Recent events">
      <div className="rp-card__h"><h2>Recent events</h2></div>
      {!ev.loaded && <p className="gp-small rz-faint">Reading the events.</p>}
      {ev.loaded && list.length === 0 && <p className="gp-small rz-faint">Nothing has happened lately.</p>}
      <ul className="gp-events">
        {list.map((e) => <li key={e.seq}><span className="rz-faint gp-small">{whenText(typeof e.time === 'number' ? e.time : null)}</span> {eventText(e)}</li>)}
      </ul>
    </section>
  )
}

export function AutomationPanel() {
  const dl = useDownloads(true)
  if (dl.missing && !dl.data) return <Missing what="The Fleet" />
  return (
    <div className="gp-auto">
      {dl.data ? <Downloads d={dl.data} onDone={dl.reload} /> : <p className="gp-note" role="status">{dl.error ? `The downloads could not be read: ${dl.error}` : 'Reading the download rules.'}</p>}
      <Watches />
      <Events />
    </div>
  )
}
