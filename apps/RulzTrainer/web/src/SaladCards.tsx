// A send to SaladCloud and a machine there, each as a card with what may be done about it. A stop asks first and says what is
// lost: a SaladCloud machine never comes back with its files.
import { useState, type ReactNode } from 'react'
import { AppLink } from './components'
import * as I from './icons'
import { errorText, hoursText, perHour, usd } from './gpusModel'
import { burn, machineLook, machineMenu, machineMoney, machineMoves, money, saladCalls, stopText, whenEnds, type SaladMachine, type SaladSend } from './saladModel'
import { SALAD_STOP, SALAD_STOP_COST } from './remoteModel'
import { runHref } from './route'
import { currentStep, stateWord } from './sendModel'
import { StepRow } from './SendProgress'
import { toast } from './toast'
import { Dialog } from './ui'

/** The question before a step that ends something. */
function Ask(props: { title: string; desc: string; keep: string; act: string; busy: boolean; onAct: () => void; onClose: () => void; children?: ReactNode }) {
  return (
    <Dialog
      title={props.title}
      desc={props.desc}
      onClose={props.onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={props.onClose}>{props.keep}</button>
        <button type="button" className="rz-btn rz-btn--danger" disabled={props.busy} onClick={props.onAct}>{props.act}</button>
      </>}
    >{props.children}</Dialog>
  )
}

/** One step at a time: its button is off while it goes, and what went wrong is said. */
function useAct(onChanged: () => void, onDone: () => void) {
  const [busy, setBusy] = useState(false)
  const act = async <T,>(call: () => Promise<T>, done?: string | ((answer: T) => string)) => {
    setBusy(true)
    try {
      const answer = await call()
      if (done) toast(typeof done === 'string' ? done : done(answer))
    } catch (e) {
      toast(errorText(e), 'error')
    } finally {
      setBusy(false)
      onDone()
      onChanged()
    }
  }
  return { busy, act }
}

export function SaladSendCard({ send, onChanged }: { send: SaladSend; onChanged: () => void }) {
  const [ask, setAsk] = useState<'cancel' | 'stop' | null>(null)
  const [open, setOpen] = useState(false)
  const { busy, act } = useAct(onChanged, () => setAsk(null))
  const close = () => setAsk(null)
  const now = currentStep(send)
  const bad = send.state === 'failed' || send.state === 'interrupted'
  const off = send.state === 'cancelled' // (the person's own choice: said once, not as an error)
  const nowhere = send.between && !send.moved // (no machine is there: its step waits, and says so)
  const step = (x: SaladSend['steps'][number]) => <StepRow key={x.key} s={nowhere && x.state === 'going' ? { ...x, state: 'waiting' } : x} />
  return (
    <section className={`sd-card sd-card--${send.state} sl-send${nowhere ? ' sl-send--nowhere' : ''}`} aria-label={`Send ${send.job}`} data-salad-send={send.id}>
      <div className="sd-card__h">
        <b className="sd-card__job">{send.job}</b>
        <span className={`rz-badge rz-badge--sm${bad ? ' rz-badge--danger' : send.state === 'running' || send.state === 'done' ? ' rz-badge--ok' : ''}`}>{send.stopping ? 'Stopping' : stateWord(send.state)}</span>
        <span className="rz-faint sd-card__where">{send.label}{send.per_hour != null ? ` · ${perHour(send.per_hour)}` : ''}</span>
        <span className="grow" />
        {send.run_id && <AppLink href={runHref(send.run_id)} className="rz-btn rz-btn--secondary rz-btn--sm"><I.ExternalLink className="rz-icon" aria-hidden />Open the run</AppLink>}
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? 'Less' : 'Steps'}</button>
      </div>
      <ul className="sd-steps">{(open ? send.steps : now && !off ? [now] : []).map(step)}</ul>
      {send.stopping && <p className="sd-small" role="status">{SALAD_STOP}</p>}
      {send.moved && <p className="rz-muted sd-small" role={send.between ? 'status' : undefined} data-moved>{send.moved}</p>}
      {send.error && !(off && send.result) && <p className="sd-err" role="alert"><I.Error className="rz-icon" aria-hidden />{send.error}</p>}
      {send.warnings.length > 0 && <ul className="sd-warn">{send.warnings.map((w, i) => <li key={i}><I.Warn className="rz-icon" aria-hidden />{w}</li>)}</ul>}
      {send.between && !send.actions.cancel && <p className="rz-muted sd-small">To end the run, press Stop the machine on its card under Machines.</p>}
      {send.result && <p className="rz-faint sd-small">{send.result}</p>}
      <div className="sd-acts">
        {send.actions.cancel && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} onClick={() => setAsk('cancel')}><I.X className="rz-icon" aria-hidden />Cancel</button>}
        {send.actions.stop && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} onClick={() => setAsk('stop')}><I.Stop className="rz-icon" aria-hidden />Stop the run</button>}
        {send.actions.dismiss && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={() => void act(() => saladCalls.dismiss(send.id))}>Dismiss</button>}
      </div>
      {ask === 'cancel' && (
        <Ask title={`Cancel the send of ${send.job}?`} desc={send.moves > 0 ? 'The run does not go on, and its machine ends. What is on this PC stays here.' : 'The training has not begun. The machine ends, and what was copied there is gone.'} keep="Keep sending" act="Cancel the send" busy={busy} onClose={close}
          onAct={() => void act(() => saladCalls.cancel(send.id), 'The send is cancelled. Leave this app open until its machine shows Ended.')} />
      )}
      {ask === 'stop' && (
        <Ask title={`Stop the run ${send.job}?`} desc={SALAD_STOP_COST} keep="Keep training" act="Stop the run" busy={busy} onClose={close}
          onAct={() => void act(() => saladCalls.stopRun(send.id), 'The run is stopping. Its machine ends when the files are here.')} />
      )}
    </section>
  )
}

const toneClass = { ok: ' rz-badge--ok', warn: ' rz-badge--warn', danger: ' rz-badge--danger', '': '' }

/** `canStopRun`: its send has the button that brings the files first. */
export function SaladMachineCard({ m, canStopRun, local, portal, onChanged }: { m: SaladMachine; canStopRun: boolean; local: boolean; portal: string; onChanged: () => void }) {
  const [ask, setAsk] = useState<'stop' | 'limit' | 'forget' | null>(null)
  const { busy, act } = useAct(onChanged, () => setAsk(null))
  const close = () => setAsk(null)
  const look = machineLook(m)
  const menu = machineMenu(m, local)
  const ends = m.open ? whenEnds(m) : ''
  const moves = machineMoves(m)
  const why = [menu.limit, menu.forget].find((g) => g?.disabled)?.reason
  return (
    <article className={`gp-card gp-card--${look.tone}`} aria-label={`SaladCloud machine ${m.label}`} data-machine={m.id}>
      <header className="gp-card__h sl-card__h">
        <div className="gp-card__t"><b>{m.gpu || 'Machine'}</b><span className="rz-faint gp-small">{m.label}{m.job ? ` · ${m.job}` : ''}</span></div>
        <span className={`rz-badge${toneClass[look.tone]}`}>{look.label}</span>
      </header>
      <p className="gp-meta rz-tnum">{machineMoney(m)}</p>
      {!m.ours && <p className="rz-muted gp-small">This app has no record of it: it was made by hand, or by this app on another PC. It has no spending limit here.</p>}
      {m.alert && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden /><span>{m.alert} <a className="rz-link" href={portal} target="_blank" rel="noopener noreferrer">Open the Portal</a></span></p>}
      {m.message && <p className="rz-muted gp-small">{m.message}</p>}
      {moves && <p className="rz-muted gp-small">{moves}</p>}
      {ends && <p className="rz-muted gp-small">{ends}</p>}
      <div className="sd-acts">
        {menu.stop && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} onClick={() => setAsk('stop')}><I.Stop className="rz-icon" aria-hidden />Stop the machine</button>}
        {menu.limit && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy || menu.limit.disabled} title={menu.limit.reason || undefined} onClick={() => setAsk('limit')}>Change the limit</button>}
        {menu.forget && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy || menu.forget.disabled} title={menu.forget.reason || undefined} onClick={() => setAsk('forget')}>Remove from this list</button>}
      </div>
      {why && <p className="rz-faint gp-small">{why}</p>}
      {ask === 'stop' && (
        <Ask title={`Stop the machine ${m.label}?`} desc={stopText(m, canStopRun)} keep={m.state === 'moving' ? 'Keep looking' : 'Keep it running'} act="Stop it now" busy={busy} onClose={close}
          onAct={() => void act(() => saladCalls.stopMachine(m), (r) => (r.taken ? 'SaladCloud took the stop. The machine is watched until it has ended.' : 'The stop is saved, but SaladCloud has not taken it yet. Leave this app open until the machine shows Ended.'))} />
      )}
      {ask === 'limit' && <LimitDialog m={m} busy={busy} onClose={close} onSave={(d) => void act(() => saladCalls.setLimit(m, d), 'The new spending limit is saved.')} />}
      {ask === 'forget' && (
        <Ask title={`Remove ${m.label} from this list?`} desc="This app cannot see the machine any more, so it cannot stop it. It may still cost money. Look in the SaladCloud Portal and stop it there first. Then remove it here." keep="Not yet" act="Remove from this list" busy={busy} onClose={close}
          onAct={() => void act(() => saladCalls.forget(m), 'This app does not look after that machine any more.')}>
          <p className="gp-small"><a className="rz-link" href={portal} target="_blank" rel="noopener noreferrer">Open the SaladCloud Portal</a></p>
        </Ask>
      )}
    </article>
  )
}

function LimitDialog({ m, busy, onSave, onClose }: { m: SaladMachine; busy: boolean; onSave: (dollars: number) => void; onClose: () => void }) {
  const [text, setText] = useState(m.limit == null ? '' : String(m.limit))
  const d = money(text)
  const spent = m.spent ?? 0
  const why = d == null ? 'Type an amount in dollars.' : d <= spent ? `It must be more than the ${usd(spent)} spent so far.` : d > 1000 ? 'It can be $1000 at most.' : ''
  return (
    <Dialog
      title="Change the spending limit"
      desc="At the limit this app ends the machine. What is not on this PC by then is lost."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={busy || !!why} title={why || undefined} onClick={() => { if (d != null) onSave(d) }}>Save the limit</button>
      </>}
    >
      <div className="gp-dlg">
        <label className="gp-f"><span>New limit in dollars, for the whole run</span>
          <input className="rz-input gp-num" data-autofocus inputMode="decimal" aria-label="New spending limit in dollars" value={text} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && d != null && !why && !busy) onSave(d) }} />
        </label>
        <p className="gp-small rz-muted" role="status">{why || (m.price ? `${usd(spent)} is spent. The rest pays for about ${hoursText(((d as number) - spent) / burn(m))} at ${perHour(burn(m))}.` : '')}</p>
      </div>
    </Dialog>
  )
}
