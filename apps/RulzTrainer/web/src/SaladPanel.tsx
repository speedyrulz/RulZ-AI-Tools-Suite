// SaladCloud's part of the GPUs page: what is open there and what it costs, the sends, and the machines.
import { useEffect, useState } from 'react'
import { AppLink } from './components'
import * as I from './icons'
import { errorText, perHour } from './gpusModel'
import { SETTINGS_HREF } from './route'
import { SaladMachineCard, SaladSendCard } from './SaladCards'
import { machineKey, saladCalls, type SaladMachine } from './saladModel'
import { toast } from './toast'
import { useSaladAccount, useSaladMachines, useSaladSends } from './useSalad'

export function SaladPanel() {
  const acct = useSaladAccount()
  const sends = useSaladSends()
  const own = useSaladMachines()
  const [seen, setSeen] = useState<SaladMachine[] | null>(null)
  const [busy, setBusy] = useState(false)
  const a = acct.data
  const local = a?.local ?? false
  const again = () => { sends.reload(); own.reload(); acct.reload() }
  const look = async () => {
    setBusy(true)
    try {
      setSeen((await saladCalls.look()).machines)
    } catch (e) {
      toast(errorText(e), 'error')
    } finally {
      setBusy(false)
    }
  }
  const mine = own.data?.machines ?? []
  // what the look found beside this app's own list; its own records stay current by themselves
  const others = (seen ?? []).filter((m) => !mine.some((x) => machineKey(x) === machineKey(m) && x.open))
  const machines = [...mine.filter((m) => !others.some((o) => machineKey(o) === machineKey(m))), ...others]
  const states = mine.map((m) => `${machineKey(m)} ${m.open}`).join('\n')
  useEffect(() => { if (seen) void look() }, [states]) // (one that was seen may have ended since)
  const open = machines.filter((m) => m.open)
  const left = machines.filter((m) => !m.open && (m.left_alone || m.on))
  const over = machines.filter((m) => !m.open && !left.includes(m))
  const more = a?.others ?? 0 // (this app does not end these)
  const rows = sends.data?.sends ?? []
  const error = acct.error || sends.error || own.error || a?.message
  const nothing = !error && a?.open === 0 && a.others === 0 && !open.length && !left.length // (null: nobody knows)
  return (
    <>
      {a && !a.ready && (
        <p className="gp-note gp-note--warn"><I.Warn className="rz-icon" aria-hidden />
          <span>SaladCloud is not set up yet. Add the API key, the organization and the project under <AppLink className="rz-link" href={SETTINGS_HREF}>Settings, SaladCloud</AppLink>{local ? '' : ', in a browser on this PC'}.</span>
        </p>
      )}
      {error && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      {a && (
        <div className="gp-acct" role="status" aria-label="SaladCloud account">
          <I.Cloud className="rz-icon" aria-hidden />
          {a.open == null ? <span className="rz-muted">What is open there is not known now</span> : (
            <>
              <span><b>{Math.max(a.open, open.length)}</b> <span className="rz-muted">{Math.max(a.open, open.length) === 1 ? 'machine open' : 'machines open'}</span></span>
              <span className="rz-muted">{a.per_hour ? `billing ${perHour(a.per_hour)}` : nothing ? 'no machine with RulZ AI Trainer is billed now' : ''}</span>
            </>
          )}
          <span className="grow" />
          <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy || !a.ready} title="Asks SaladCloud for machines that this app has no record of" onClick={() => void look()}><I.RotateCcw className="rz-icon" aria-hidden />Look for other machines</button>
        </div>
      )}
      {more > 0 && (
        <p className="gp-note gp-note--warn"><I.Warn className="rz-icon" aria-hidden />
          <span>{more} more {more === 1 ? 'machine' : 'machines'} with RulZ AI Trainer {more === 1 ? 'runs' : 'run'} in your SaladCloud project. This app does not look after {more === 1 ? 'it, so it does not end it' : 'them, so it does not end them'}. Press Look for other machines to see {more === 1 ? 'it' : 'them'} and to stop {more === 1 ? 'it' : 'them'}.</span>
        </p>
      )}
      {sends.data && !sends.data.runs_here && rows.length > 0 && (
        <p className="gp-note"><I.Info className="rz-icon" aria-hidden /><span>Another window of RulZ AI Trainer on this PC looks after the sends. Keep that one open.</span></p>
      )}
      {seen && !others.length && !more && <p className="gp-note" role="status"><I.Info className="rz-icon" aria-hidden /><span>No other machine with RulZ AI Trainer is in your SaladCloud project.</span></p>}
      {rows.length > 0 && (
        <section className="gp-sd" aria-label="Sends to SaladCloud">
          <h2 className="gp-sub">Sends</h2>
          {rows.map((x) => <SaladSendCard key={x.id} send={x} onChanged={again} />)}
        </section>
      )}
      {open.length > 0 && (
        <section className="sl-machines" aria-label="SaladCloud machines">
          <h2 className="gp-sub">Machines</h2>
          <div className="gp-grid">{open.map((m) => <SaladMachineCard key={machineKey(m)} m={m} canStopRun={rows.some((x) => x.id === m.send && x.actions.stop)} local={local} portal={a?.portal ?? ''} onChanged={again} />)}</div>
        </section>
      )}
      {left.length > 0 && (
        <section className="sl-machines" aria-label="Machines that this app does not look after">
          <h2 className="gp-sub">Not looked after</h2>
          <div className="gp-grid">{left.map((m) => <SaladMachineCard key={machineKey(m)} m={m} canStopRun={false} local={local} portal={a?.portal ?? ''} onChanged={again} />)}</div>
        </section>
      )}
      {own.data && open.length === 0 && !more && !left.length && <p className="gp-note"><I.Info className="rz-icon" aria-hidden /><span>This app has no SaladCloud machine open. One is ordered for each run that you send from the Train page, and it ends with that run.</span></p>}
      {over.length > 0 && (
        <details className="gp-sd"><summary>{over.length} {over.length === 1 ? 'machine has' : 'machines have'} ended</summary>
          <div className="gp-grid">{over.map((m) => <SaladMachineCard key={machineKey(m)} m={m} canStopRun={rows.some((x) => x.id === m.send && x.actions.stop)} local={local} portal={a?.portal ?? ''} onChanged={again} />)}</div>
        </details>
      )}
    </>
  )
}
