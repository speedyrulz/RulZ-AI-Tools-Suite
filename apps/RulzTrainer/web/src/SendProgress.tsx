// The progress of a send: its steps (rent to after), the countdown, the error and what may be done (cancel with a
// confirm, retry, keep, after-run stop or leave, destroy on this PC, dismiss). docs/new-ui-contract-p6-send.md.
import { useState } from 'react'
import { AppLink } from './components'
import * as I from './icons'
import { LOCAL_REASON, localGate } from './gpusModel'
import { toast } from './toast'
import { Dialog } from './ui'
import { countdownText, currentStep, sendCalls, sendRunHref, stateWord, STEP_LABEL, type Send, type SendStep } from './sendModel'
import { useSends } from './useSends'

const errText = (e: unknown): string => (e instanceof Error && e.message ? e.message : 'The request failed')

function StepIcon({ s }: { s: SendStep['state'] }) {
  if (s === 'done') return <I.Check className="rz-icon" aria-hidden />
  if (s === 'failed') return <I.Error className="rz-icon" aria-hidden />
  if (s === 'going') return <I.Play className="rz-icon" aria-hidden />
  if (s === 'skipped') return <I.SkipForward className="rz-icon" aria-hidden />
  return <I.Clock className="rz-icon" aria-hidden />
}

export function StepRow({ s }: { s: SendStep }) {
  const pct = s.frac != null ? Math.round(Math.max(0, Math.min(1, s.frac)) * 100) : null
  return (
    <li className={`sd-step sd-step--${s.state}`} data-step={s.key} data-state={s.state}>
      <StepIcon s={s.state} />
      <span className="sd-step__t"><b>{s.label || STEP_LABEL[s.key] || s.key}</b>{s.text ? <span className="rz-faint"> {s.text}</span> : null}<span className="rz-sr"> ({s.state})</span></span>
      {s.state === 'going' && (
        <div className="rz-progress sd-step__bar" role="progressbar" aria-label={`${s.label || s.key} progress`} aria-valuenow={pct ?? undefined} aria-valuemin={0} aria-valuemax={100}>
          {pct == null ? <div className="rz-progress__fill rz-progress__fill--busy" /> : <div className="rz-progress__fill" style={{ width: `${Math.max(2, pct)}%` }} />}
        </div>
      )}
    </li>
  )
}

/** One send. `compact` shows its current step only until opened (the strip on the Runs page). */
export function SendCard({ send, local, onChanged, compact = false }: { send: Send; local: boolean; onChanged: (s?: Send) => void; compact?: boolean }) {
  const [open, setOpen] = useState(!compact)
  const [busy, setBusy] = useState(false)
  const [dlg, setDlg] = useState<'cancel' | 'destroy' | null>(null)
  const [keepInstance, setKeepInstance] = useState<'keep' | 'stop'>('keep')
  const act = send.actions
  const href = sendRunHref(send)
  const cur = currentStep(send)
  const run = async (fn: () => Promise<{ send?: Send } | { ok: boolean } | unknown>, done?: string) => {
    setBusy(true)
    try {
      const r = (await fn()) as { send?: Send } | null
      if (done) toast(done)
      onChanged(r?.send)
    } catch (e) {
      toast(errText(e), 'error')
    } finally {
      setBusy(false)
      setDlg(null)
    }
  }
  const destroyGate = localGate(local)
  const left = countdownText(send.countdown, send.action)
  const ended = send.state === 'done' || send.state === 'failed' || send.state === 'cancelled' || send.state === 'interrupted'
  return (
    <section className={`sd-card sd-card--${send.state}`} aria-label={`Send ${send.job}`} data-send={send.id}>
      <div className="sd-card__h">
        <b className="sd-card__job">{send.job}</b>
        <span className={`rz-badge rz-badge--sm${send.state === 'failed' || send.state === 'interrupted' ? ' rz-badge--danger' : send.state === 'running' || send.state === 'done' ? ' rz-badge--ok' : ''}`}>{stateWord(send.state)}</span>
        <span className="rz-faint sd-card__where">{send.instance != null ? `Instance ${send.instance}${send.label ? ` (${send.label})` : ''}` : 'Renting'}</span>
        <span className="grow" />
        {href && <AppLink href={href} className="rz-btn rz-btn--secondary rz-btn--sm"><I.ExternalLink className="rz-icon" aria-hidden />Open the run</AppLink>}
        {compact && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? 'Less' : 'Steps'}</button>}
      </div>
      {!open && cur && <ul className="sd-steps"><StepRow s={cur} /></ul>}
      {open && <ul className="sd-steps">{send.steps.map((s) => <StepRow key={s.key} s={s} />)}</ul>}
      {send.error && <p className="sd-err" role="alert"><I.Error className="rz-icon" aria-hidden />{send.error}</p>}
      {send.warnings.length > 0 && open && <ul className="sd-warn">{send.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>}
      {left && <p className="sd-count" role="status"><I.Clock className="rz-icon" aria-hidden />{left}</p>}
      <div className="sd-acts">
        {act.cancel && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} onClick={() => setDlg('cancel')}><I.X className="rz-icon" aria-hidden />Cancel</button>}
        {act.retry && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} onClick={() => run(() => sendCalls.retry(send.id), 'Trying again from the failed step.')}><I.RotateCcw className="rz-icon" aria-hidden />Retry</button>}
        {act.keep && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} title="Leave the instance running after the run" onClick={() => run(() => sendCalls.keep(send.id), 'The instance is kept: nothing stops it after the run.')}>Keep the instance</button>}
        {act.after && send.after !== 'stop' && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={() => run(() => sendCalls.setAfter(send.id, 'stop'), 'The instance stops after the run.')}>Stop it after the run</button>}
        {act.after && send.after !== 'leave' && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={() => run(() => sendCalls.setAfter(send.id, 'leave'), 'The instance is left running after the run.')}>Leave it running</button>}
        {(act.destroy || send.destroy_why) && send.after !== 'destroy' && (
          <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy || !act.destroy || destroyGate.disabled} title={destroyGate.disabled ? LOCAL_REASON : send.destroy_why || undefined} onClick={() => setDlg('destroy')}><I.Trash className="rz-icon" aria-hidden />Destroy after the run</button>
        )}
        {ended && act.dismiss && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={() => run(() => sendCalls.dismiss(send.id))}>Dismiss</button>}
      </div>
      {act.destroy && destroyGate.disabled && <p className="rz-faint sd-small">{LOCAL_REASON}</p>}
      {!act.destroy && send.destroy_why && <p className="rz-faint sd-small">{send.destroy_why}</p>}
      {dlg === 'cancel' && (
        <Dialog
          title={`Cancel the send of ${send.job}?`}
          desc="This only works before the run is queued on the instance."
          onClose={() => setDlg(null)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setDlg(null)}>Keep sending</button>
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => run(() => sendCalls.cancel(send.id, keepInstance), 'The send is cancelled.')}>Cancel the send</button>
          </>}
        >
          <fieldset className="sd-radios">
            <legend className="rz-faint">What happens to the instance</legend>
            <label><input type="radio" name={`ia-${send.id}`} checked={keepInstance === 'keep'} onChange={() => setKeepInstance('keep')} /> Keep it running</label>
            <label><input type="radio" name={`ia-${send.id}`} checked={keepInstance === 'stop'} onChange={() => setKeepInstance('stop')} /> Stop it</label>
          </fieldset>
        </Dialog>
      )}
      {dlg === 'destroy' && (
        <Dialog
          title={`Destroy instance ${send.instance ?? ''} after the run?`}
          desc="The instance and everything on it is deleted when the run and its download are done. This cannot be undone."
          onClose={() => setDlg(null)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setDlg(null)}>Keep the instance</button>
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => run(() => sendCalls.destroy(send.id), 'The instance is destroyed after the run.')}>Destroy it after the run</button>
          </>}
        />
      )}
    </section>
  )
}

/** Active sends as a strip (the Runs page): hidden while there is none. */
export function SendStrip({ local }: { local?: boolean }) {
  return <SendStripView s={useSends(true, true)} local={local} />
}

/** The strip drawn from a sends list the caller already reads (the GPUs page shares it with its instance cards). */
export function SendStripView({ s, local }: { s: ReturnType<typeof useSends>; local?: boolean }) {
  const list = s.data?.sends ?? []
  if (!s.available || list.length === 0) return null
  const isLocal = local ?? s.data?.local ?? false
  return (
    <section className="sd-strip" aria-label="Sends to vast.ai">
      <h2 className="sd-strip__h">Sending to vast.ai <span className="rn-grp__n">{list.length}</span></h2>
      {list.map((x) => <SendCard key={x.id} send={x} local={isLocal} compact onChanged={() => s.reload()} />)}
    </section>
  )
}
